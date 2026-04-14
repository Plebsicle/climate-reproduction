import os
from pathlib import Path
import csv
import hashlib
import pickle
import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from tqdm.autonotebook import tqdm
from torch.utils.data import DataLoader, ConcatDataset, RandomSampler

import argparse
import re

from RemoteSensingCO2Estimation.models.model_multitask import *
print('running on...', device)

PROJECT_ROOT = Path(__file__).resolve().parent


def torch_load_checkpoint(path, *, map_location):
    """Load a checkpoint across PyTorch versions.

    PyTorch 2.6+ defaults `torch.load(..., weights_only=True)` which can fail
    for older checkpoints containing NumPy scalar types. If that happens,
    retry with `weights_only=False`.
    """
    try:
        return torch.load(str(path), map_location=map_location)
    except Exception as exc:
        msg = str(exc)
        if 'Weights only load failed' in msg or 'weights_only' in msg:
            try:
                print('WARNING: safe checkpoint load failed; retrying with weights_only=False (trusted checkpoints only)')
                return torch.load(str(path), map_location=map_location, weights_only=False)
            except TypeError:
                # Older torch without `weights_only` kwarg.
                return torch.load(str(path), map_location=map_location)
        raise


def stable_hash_to_unit_interval(text, *, seed=0):
    """Deterministically map a string to [0, 1)."""
    h = hashlib.sha1((str(seed) + '|' + str(text)).encode('utf-8')).hexdigest()
    return int(h[:8], 16) / 2**32


def append_row_to_csv(path, fieldnames, row):
    dir_path = os.path.dirname(path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
    write_header = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def serialize_preprocessing_stats(stats):
    out = dict(stats)
    for key in ('weather_min', 'weather_max'):
        if key in out and hasattr(out[key], 'tolist'):
            out[key] = out[key].tolist()
    return out


def resolve_input_dir(path_value, required_children):
    """Resolve project-relative directories and support nested extracted archives."""
    base_candidates = [Path(path_value)]
    if not Path(path_value).is_absolute():
        base_candidates.append(PROJECT_ROOT / path_value)

    tried = []
    for base_path in base_candidates:
        for candidate in (base_path, base_path / base_path.name):
            tried.append(str(candidate))
            if candidate.is_dir() and all((candidate / child).exists() for child in required_children):
                return candidate.resolve()
    raise FileNotFoundError(
        "Could not find a directory for '{}' with children {}. Tried: {}".format(
            path_value, ', '.join(required_children), ', '.join(tried)))


def resolve_input_file(path_value):
    file_path = Path(path_value)
    candidates = [file_path]
    if not file_path.is_absolute():
        candidates.append(PROJECT_ROOT / file_path)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError("Could not find file '{}'.".format(path_value))


def resolve_output_dir(path_value):
    output_path = Path(path_value)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    return output_path.resolve()


def multi_acc(y_pred, y_test):
    y_pred_softmax = torch.log_softmax(y_pred, dim=1)
    _, y_pred_tags = torch.max(y_pred_softmax, dim=1)

    correct_pred = (y_pred_tags == y_test).float()
    acc = correct_pred.sum() / len(correct_pred)

    return acc


def compute_batch_iou(seg_logits, seg_targets, *, threshold=0.0, eps=1e-6):
    """Compute IoU per sample for binary segmentation.

    Uses a logit threshold (default 0.0 -> prob 0.5). Handles empty masks by
    setting IoU=1 when union==0.
    """
    if seg_targets.ndim == 3:
        seg_targets = seg_targets.unsqueeze(1)

    pred = (seg_logits >= threshold)
    true = (seg_targets > 0.5)

    intersection = (pred & true).sum(dim=(1, 2, 3)).float()
    union = (pred | true).sum(dim=(1, 2, 3)).float()
    iou = intersection / (union + eps)
    iou = torch.where(union == 0, torch.ones_like(iou), iou)
    return iou


def focal_kpi_weight(kpi_ema, *, gamma=1.0, eps=1e-6):
    """Focal-style weight from a KPI value in (0, 1].

    Implements: - (1 - k)^gamma * log(k)
    """
    k = float(kpi_ema)
    k = min(max(k, eps), 1.0 - eps)
    return -((1.0 - k) ** float(gamma)) * float(np.log(k))


def first_nonfinite_param_name(model):
    for name, param in model.named_parameters():
        if not torch.isfinite(param).all().item():
            return name
    return None


def l2_weights_penalty(model):
    penalty = None
    for param in model.parameters():
        if not param.requires_grad:
            continue
        term = torch.sum(torch.square(param))
        penalty = term if penalty is None else (penalty + term)
    if penalty is None:
        penalty = torch.tensor(0.0)
    return penalty


def train_model(model, params, opt, channels, datadir, seglabeldir, reg_file, checkpoint_dir):
    """Wrapper function for model training.
    :param model: model instance
    :param params: parameters
    :param opt: optimizer instance
    :param channels: list of channels indices
    :param datadir: path to satellite images
    :param seglabeldir: path to segmentation labels
    :param reg_file: path to csv file for regression
    :param checkpoint_dir: path to model checkpoints"""
    from RemoteSensingCO2Estimation.dataset_multitask import (
        create_dataset,
        multitask_collate_fn,
        compute_preprocessing_stats,
        inverse_transform_gen_output,
        normalize_filename_key,
        collect_image_filename_keys,
    )

    exp_out_dir = os.path.join(checkpoint_dir, params.exp_name)

    os.makedirs(os.path.join(exp_out_dir, 'regression_checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(exp_out_dir, 'segmentation_checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(exp_out_dir, 'classification_checkpoints'), exist_ok=True)

    reg_data = pd.read_csv(reg_file)
    reg_data = reg_data.copy()
    reg_data['filename_key'] = reg_data['filename'].apply(lambda name: normalize_filename_key(name))

    train_dir_120 = os.path.join(datadir, 'training', '120x120')
    train_dir_300 = os.path.join(datadir, 'training', '300x300')
    train_keys_all = set()
    if os.path.isdir(train_dir_120):
        train_keys_all |= collect_image_filename_keys(train_dir_120)
    if os.path.isdir(train_dir_300):
        train_keys_all |= collect_image_filename_keys(train_dir_300)

    # Internal validation split from training set (by plant lat/lon by default).
    val_fraction = float(getattr(params, 'val_fraction', 0.1) or 0.0)
    val_seed = int(getattr(params, 'val_split_seed', 42) or 0)
    split_by_plant = bool(getattr(params, 'split_by_plant', True))

    train_keys = set(train_keys_all)
    val_keys = set()

    if val_fraction > 0.0:
        train_rows = reg_data[reg_data['filename_key'].isin(train_keys_all)].copy()
        if split_by_plant:
            plant_id = (
                train_rows['lat'].round(5).astype(str)
                + '_'
                + train_rows['lon'].round(5).astype(str)
            )
            train_rows = train_rows.assign(plant_id=plant_id)
            unique_plants = sorted(train_rows['plant_id'].unique().tolist())
            val_plants = {
                pid for pid in unique_plants
                if stable_hash_to_unit_interval(pid, seed=val_seed) < val_fraction
            }
            val_rows = train_rows[train_rows['plant_id'].isin(val_plants)]
            train_rows_split = train_rows[~train_rows['plant_id'].isin(val_plants)]
            val_keys = set(val_rows['filename_key'].unique().tolist())
            train_keys = set(train_rows_split['filename_key'].unique().tolist())
        else:
            # observation-level split
            val_keys = {
                key for key in train_keys_all
                if stable_hash_to_unit_interval(key, seed=val_seed) < val_fraction
            }
            train_keys = set(train_keys_all) - set(val_keys)

        if len(train_keys) == 0 or len(val_keys) == 0:
            raise ValueError(
                'Internal train/val split failed (empty split). '
                'Try reducing --val-fraction or use a different --val-split-seed.')

    # Strict train-only preprocessing statistics
    stats_reg = reg_data[reg_data['filename_key'].isin(train_keys)].copy()
    preprocessing_stats = compute_preprocessing_stats(stats_reg)

    # create datasets
    data_train_120x120 = create_dataset(
        datadir=train_dir_120 + os.sep,
        seglabeldir=os.path.join(seglabeldir, 'training', '120x120') + os.sep,
        reg_data=reg_data,
        mult=4,
        train=True,
        channels=channels,
        preprocessing='paper',
        preprocessing_stats=preprocessing_stats,
        allowed_filename_keys=train_keys,
    )

    data_train_300x300 = create_dataset(
        datadir=train_dir_300 + os.sep,
        seglabeldir=os.path.join(seglabeldir, 'training', '300x300') + os.sep,
        reg_data=reg_data,
        mult=4,
        train=True,
        channels=channels,
        size=300,
        preprocessing='paper',
        preprocessing_stats=preprocessing_stats,
        allowed_filename_keys=train_keys,
    )

    if val_fraction > 0.0:
        data_val_120x120 = create_dataset(
            datadir=train_dir_120 + os.sep,
            seglabeldir=os.path.join(seglabeldir, 'training', '120x120') + os.sep,
            reg_data=reg_data,
            mult=1,
            train=False,
            channels=channels,
            preprocessing='paper',
            preprocessing_stats=preprocessing_stats,
            allowed_filename_keys=val_keys,
        )
        data_val_300x300 = create_dataset(
            datadir=train_dir_300 + os.sep,
            seglabeldir=os.path.join(seglabeldir, 'training', '300x300') + os.sep,
            reg_data=reg_data,
            mult=1,
            train=False,
            channels=channels,
            size=300,
            preprocessing='paper',
            preprocessing_stats=preprocessing_stats,
            allowed_filename_keys=val_keys,
        )
        data_val = ConcatDataset([data_val_120x120, data_val_300x300])
        print('internal validation split enabled')
        print('train keys:', len(train_keys), 'val keys:', len(val_keys))
    else:
        data_val = create_dataset(
            datadir=os.path.join(datadir, 'validation') + os.sep,
            seglabeldir=os.path.join(seglabeldir, 'validation') + os.sep,
            reg_data=reg_data,
            mult=1,
            channels=channels,
            preprocessing='paper',
            preprocessing_stats=preprocessing_stats,
        )

    data_train = ConcatDataset([data_train_120x120, data_train_300x300])

    if len(data_train) == 0:
        raise ValueError('Training dataset is empty. Please verify the image, label, and CSV paths.')
    if len(data_val) == 0:
        raise ValueError('Validation dataset is empty. Please verify the validation image, label, and CSV filename formats.')

    print('train 120x120 samples:', len(data_train_120x120))
    print('train 300x300 samples:', len(data_train_300x300))
    print('validation samples:', len(data_val))

    # draw random subsamples
    train_sampler = RandomSampler(data_train, replacement=True, num_samples=int(2 * len(data_train) / 3))

    # initialize data loaders
    train_dl = DataLoader(data_train, batch_size=params.bs,
                          num_workers=params.num_workers,
                          pin_memory=torch.cuda.is_available(),
                          sampler=train_sampler,
                          collate_fn=multitask_collate_fn)

    val_dl = DataLoader(data_val, batch_size=params.bs,
                        num_workers=params.num_workers,
                        pin_memory=torch.cuda.is_available(),
                        collate_fn=multitask_collate_fn)

    best_reg_mae, best_val_iou, best_val_acc = np.inf, 0.0, 0.0

    start_epoch = getattr(params, 'start_epoch', 0) or 0
    resume_path = getattr(params, 'resume', None)
    if resume_path:
        resume_path = resolve_input_file(resume_path)
        print('resuming from:', resume_path)
        if str(resume_path).lower().endswith('.pt'):
            ckpt = torch_load_checkpoint(resume_path, map_location=device)
            model.load_state_dict(ckpt['model'])
            if 'optimizer' in ckpt:
                opt.load_state_dict(ckpt['optimizer'])
            start_epoch = int(ckpt.get('epoch', start_epoch) or start_epoch)
            best_reg_mae = ckpt.get('best_reg_mae', ckpt.get('best_mse', best_reg_mae))
            best_val_iou = ckpt.get('best_val_iou', best_val_iou)
            best_val_acc = ckpt.get('best_val_acc', best_val_acc)
        else:
            # legacy checkpoint: model state_dict only
            state = torch_load_checkpoint(resume_path, map_location=device)
            model.load_state_dict(state)
            # try to infer epoch from filename suffix like "_015.model"
            match = re.search(r'_(\d+)\.[^.]+$', str(resume_path))
            if match and start_epoch == 0:
                start_epoch = int(match.group(1)) + 1
        print('start epoch:', start_epoch)

    # define losses
    # Regression and segmentation use per-sample losses to support physics-guided scaling.
    loss_r = nn.L1Loss(reduction='none')
    loss_s = nn.BCEWithLogitsLoss(reduction='none')

    # Class weights for imbalanced fuel types (paper: manual class-weighting).
    # If --class-weights is provided, it must contain 4 comma-separated floats.
    manual_class_weights = getattr(params, 'class_weights', None)
    if manual_class_weights:
        if isinstance(manual_class_weights, str):
            parts = [p.strip() for p in manual_class_weights.split(',') if p.strip()]
            if len(parts) != 4:
                raise ValueError("--class-weights must have 4 comma-separated floats (lignite,hard coal,gas,peat/oil).")
            class_weights_np = np.asarray([float(p) for p in parts], dtype=np.float32)
        else:
            class_weights_np = np.asarray(manual_class_weights, dtype=np.float32)
            if class_weights_np.shape != (4,):
                raise ValueError("--class-weights must provide exactly 4 values.")
    else:
        class_counts = np.zeros(4, dtype=np.int64)
        for ds in (data_train_120x120, data_train_300x300):
            if hasattr(ds, 'fossil_type'):
                class_counts += np.bincount(ds.fossil_type, minlength=4)
        total = int(class_counts.sum())
        class_weights_np = np.zeros_like(class_counts, dtype=np.float32)
        nonzero = class_counts > 0
        class_weights_np[nonzero] = total / (len(class_counts) * class_counts[nonzero])

    class_weights = torch.tensor(class_weights_np, dtype=torch.float32, device=device)
    loss_c = nn.CrossEntropyLoss(weight=class_weights)

    # Paper loss uses explicit L2 penalty: + mu * ||W||_2^2
    l2_mu = float(getattr(params, 'weight_decay', 0.0) or 0.0)

    # Physics-guided scaling coefficients (paper defaults).
    k1_seg = float(getattr(params, 'physics_k1seg', 0.5))
    k2_seg = float(getattr(params, 'physics_k2seg', 0.5))
    k1_reg = float(getattr(params, 'physics_k1reg', 0.5))
    k2_reg = float(getattr(params, 'physics_k2reg', 0.5))

    physics_guidance = not bool(getattr(params, 'no_physics_guidance', False))
    no_weather = bool(getattr(params, 'no_weather', False))

    loss_weighting = str(getattr(params, 'loss_weighting', 'dynamic') or 'dynamic').lower()
    manual_lambda_seg = float(getattr(params, 'lambda_seg', 1.0))
    manual_lambda_reg = float(getattr(params, 'lambda_reg', 1.0))
    manual_lambda_cls = float(getattr(params, 'lambda_cls', 1.0))

    # KPI-based dynamic weighting (EMA + focal loss on KPI).
    kpi_alpha = float(getattr(params, 'kpi_ema_alpha', 0.8))
    kpi_gamma = float(getattr(params, 'kpi_focal_gamma', 1.0))
    kpi_iou_thr = float(getattr(params, 'kpi_iou_threshold', 0.7))
    kpi_mae_thr = float(getattr(params, 'kpi_mae_threshold', 120.0))

    ema_kpi_seg = None
    ema_kpi_reg = None
    ema_kpi_cls = None

    trace_csv_path = getattr(params, 'trace_csv', None)
    if not trace_csv_path:
        trace_csv_path = os.path.join(exp_out_dir, 'task_traces.csv')
    trace_fields = [
        'epoch',
        'train_kpi_seg', 'train_kpi_reg', 'train_kpi_cls',
        'ema_kpi_seg', 'ema_kpi_reg', 'ema_kpi_cls',
        'lambda_seg_mean', 'lambda_reg_mean', 'lambda_cls_mean',
        'train_iou', 'val_iou',
        'train_acc', 'val_acc',
        'train_mae_mw', 'val_mae_mw',
        'train_r2', 'val_r2',
        'train_mape', 'val_mape',
        'kpi_iou_threshold', 'kpi_mae_threshold',
        'val_fraction', 'val_split_seed', 'split_by_plant',
        'loss_weighting', 'physics_guidance', 'no_weather',
    ]

    for epoch in range(start_epoch, params.ep):

        model.train()

        train_total_loss_sum = 0.0
        train_seg_loss_sum = 0.0
        train_reg_loss_sum = 0.0
        train_cls_loss_sum = 0.0
        train_lambda_seg_sum = 0.0
        train_lambda_reg_sum = 0.0
        train_lambda_cls_sum = 0.0

        train_iou_sum = 0.0
        train_samples = 0
        train_cls_correct = 0

        train_kpi_seg_hits = 0
        train_kpi_reg_hits = 0

        train_reg_abs_err_sum = 0.0
        train_reg_sq_err_sum = 0.0
        train_reg_true_sum = 0.0
        train_reg_true_sq_sum = 0.0
        train_reg_mape_sum = 0.0
        train_reg_mape_count = 0

        progress = tqdm(enumerate(train_dl), desc="Train Loss: ",
                        total=len(train_dl))
        for i, batch in progress:
            x = batch['img'].float().to(device)
            w = batch['weather'].float().to(device)
            y = batch['fpt'].float().to(device)
            e = batch['gen_output'].float().to(device)
            e_raw = batch.get('gen_output_raw', batch['gen_output']).float().to(device)
            t = batch['type'].long().to(device)

            batch_size = int(x.shape[0])
            train_samples += batch_size

            w_in = torch.zeros_like(w) if no_weather else w
            seg_output, reg_output, cls_output = model(x, w_in)

            # --- KPIs (computed on unscaled regression outputs) ---
            cls_pred = torch.argmax(cls_output, dim=1)
            train_cls_correct += int((cls_pred == t).sum().item())
            kpi_cls = float((cls_pred == t).float().mean().item())

            # segmentation IoU + KPI threshold
            iou = compute_batch_iou(seg_output, y)
            train_iou_sum += float(iou.sum().item())
            train_kpi_seg_hits += int((iou >= kpi_iou_thr).sum().item())
            kpi_seg = float((iou >= kpi_iou_thr).float().mean().item())

            # regression inversion to MW + KPI threshold
            pred_raw = inverse_transform_gen_output(
                reg_output.squeeze(1),
                preprocessing_stats['gen_log_min'],
                preprocessing_stats['gen_log_max'],
            ).view(-1)
            true_raw = e_raw.view(-1)
            abs_err = torch.abs(pred_raw - true_raw)
            train_kpi_reg_hits += int((abs_err <= kpi_mae_thr).sum().item())
            kpi_reg = float((abs_err <= kpi_mae_thr).float().mean().item())

            # --- EMA update ---
            if ema_kpi_seg is None:
                ema_kpi_seg = kpi_seg
                ema_kpi_reg = kpi_reg
                ema_kpi_cls = kpi_cls
            else:
                ema_kpi_seg = kpi_alpha * kpi_seg + (1.0 - kpi_alpha) * ema_kpi_seg
                ema_kpi_reg = kpi_alpha * kpi_reg + (1.0 - kpi_alpha) * ema_kpi_reg
                ema_kpi_cls = kpi_alpha * kpi_cls + (1.0 - kpi_alpha) * ema_kpi_cls

            # --- Task weights ---
            if loss_weighting == 'dynamic':
                lambda_seg = focal_kpi_weight(ema_kpi_seg, gamma=kpi_gamma)
                lambda_reg = focal_kpi_weight(ema_kpi_reg, gamma=kpi_gamma)
                lambda_cls = focal_kpi_weight(ema_kpi_cls, gamma=kpi_gamma)
            elif loss_weighting == 'equal':
                lambda_seg = 1.0
                lambda_reg = 1.0
                lambda_cls = 1.0
            elif loss_weighting == 'manual':
                lambda_seg = manual_lambda_seg
                lambda_reg = manual_lambda_reg
                lambda_cls = manual_lambda_cls
            else:
                raise ValueError("Unknown --loss-weighting '{}'. Use dynamic|equal|manual.".format(loss_weighting))

            train_lambda_seg_sum += lambda_seg
            train_lambda_reg_sum += lambda_reg
            train_lambda_cls_sum += lambda_cls

            # --- Physics-guided per-sample loss scaling using (scaled) temp/humidity ---
            if physics_guidance:
                w_flat = w.view(-1, 4)
                temp = torch.clamp(w_flat[:, 0], 0.0, 1.0)
                humidity = torch.clamp(w_flat[:, 1], 0.0, 1.0)
                scale_seg = 1.0 + (1.0 - humidity) * k1_seg + temp * k2_seg
                scale_reg = 1.0 + (1.0 - humidity) * k1_reg + temp * k2_reg
            else:
                scale_seg = torch.ones(batch_size, device=device)
                scale_reg = torch.ones(batch_size, device=device)

            # derive losses (paper preprocessing uses scaled targets)
            loss_image_map = loss_s(seg_output, y.unsqueeze(dim=1))
            loss_image_per_sample = loss_image_map.mean(dim=(1, 2, 3))
            loss_image = (loss_image_per_sample * scale_seg).mean()

            loss_gen_vec = loss_r(reg_output, e.unsqueeze(dim=1)).view(-1)
            loss_gen = (loss_gen_vec * scale_reg).mean()

            loss_bin = loss_c(cls_output, t)

            loss_epoch = lambda_seg * loss_image + lambda_reg * loss_gen + lambda_cls * loss_bin
            if l2_mu and l2_mu > 0.0:
                loss_epoch = loss_epoch + (l2_mu * l2_weights_penalty(model))

            if not torch.isfinite(loss_epoch):
                raise ValueError(
                    'Non-finite loss encountered (NaN/Inf). '
                    'Try lowering --learning-rate and/or enabling --grad-clip-norm.')

            train_total_loss_sum += float(loss_epoch.item())
            train_seg_loss_sum += float(loss_image.item())
            train_reg_loss_sum += float(loss_gen.item())
            train_cls_loss_sum += float(loss_bin.item())

            # regression metrics in MW (unscaled)
            train_reg_abs_err_sum += float(abs_err.sum().item())
            train_reg_sq_err_sum += float(torch.square(pred_raw - true_raw).sum().item())
            train_reg_true_sum += float(true_raw.sum().item())
            train_reg_true_sq_sum += float(torch.square(true_raw).sum().item())
            nonzero_mask = true_raw != 0
            if bool(nonzero_mask.any().item()):
                train_reg_mape_sum += float((abs_err[nonzero_mask] / torch.abs(true_raw[nonzero_mask])).sum().item())
                train_reg_mape_count += int(nonzero_mask.sum().item())

            progress.set_description("Train Loss: {:.4f}".format(
                train_total_loss_sum / (i + 1)))

            # learning
            opt.zero_grad()
            loss_epoch.backward()

            grad_clip_norm = float(getattr(params, 'grad_clip_norm', 0.0) or 0.0)
            if grad_clip_norm and grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            opt.step()

        bad_param = first_nonfinite_param_name(model)
        if bad_param is not None:
            raise ValueError(
                f'Non-finite (NaN/Inf) model weights detected after epoch {epoch + 1} at: {bad_param}. '
                'Try lowering --learning-rate and/or enabling --grad-clip-norm.')

        torch.cuda.empty_cache()

        # evaluation
        model.eval()

        val_total_loss_sum = 0.0
        val_seg_loss_sum = 0.0
        val_reg_loss_sum = 0.0
        val_cls_loss_sum = 0.0

        val_iou_sum = 0.0
        val_samples = 0
        val_cls_correct = 0

        val_reg_abs_err_sum = 0.0
        val_reg_sq_err_sum = 0.0
        val_reg_true_sum = 0.0
        val_reg_true_sq_sum = 0.0
        val_reg_mape_sum = 0.0
        val_reg_mape_count = 0

        progress = tqdm(enumerate(val_dl), desc="val Loss: ",
                        total=len(val_dl))

        with torch.no_grad():
            for j, batch in progress:
                x = batch['img'].float().to(device)
                w = batch['weather'].float().to(device)
                y = batch['fpt'].float().to(device)
                e = batch['gen_output'].float().to(device)
                e_raw = batch.get('gen_output_raw', batch['gen_output']).float().to(device)
                t = batch['type'].long().to(device)

                batch_size = int(x.shape[0])
                val_samples += batch_size

                w_in = torch.zeros_like(w) if no_weather else w
                seg_output, reg_output, cls_output = model(x, w_in)

                cls_pred = torch.argmax(cls_output, dim=1)
                val_cls_correct += int((cls_pred == t).sum().item())

                iou = compute_batch_iou(seg_output, y)
                val_iou_sum += float(iou.sum().item())

                pred_raw = inverse_transform_gen_output(
                    reg_output.squeeze(1),
                    preprocessing_stats['gen_log_min'],
                    preprocessing_stats['gen_log_max'],
                ).view(-1)
                true_raw = e_raw.view(-1)
                abs_err = torch.abs(pred_raw - true_raw)

                # physics scaling factors
                if physics_guidance:
                    w_flat = w.view(-1, 4)
                    temp = torch.clamp(w_flat[:, 0], 0.0, 1.0)
                    humidity = torch.clamp(w_flat[:, 1], 0.0, 1.0)
                    scale_seg = 1.0 + (1.0 - humidity) * k1_seg + temp * k2_seg
                    scale_reg = 1.0 + (1.0 - humidity) * k1_reg + temp * k2_reg
                else:
                    scale_seg = torch.ones(batch_size, device=device)
                    scale_reg = torch.ones(batch_size, device=device)

                # derive losses (unweighted; dynamic weights are training-time only)
                loss_image_map = loss_s(seg_output, y.unsqueeze(dim=1))
                loss_image_per_sample = loss_image_map.mean(dim=(1, 2, 3))
                loss_image = (loss_image_per_sample * scale_seg).mean()

                loss_gen_vec = loss_r(reg_output, e.unsqueeze(dim=1)).view(-1)
                loss_gen = (loss_gen_vec * scale_reg).mean()

                loss_bin = loss_c(cls_output, t)

                loss_epoch = loss_image + loss_gen + loss_bin

                val_total_loss_sum += float(loss_epoch.item())
                val_seg_loss_sum += float(loss_image.item())
                val_reg_loss_sum += float(loss_gen.item())
                val_cls_loss_sum += float(loss_bin.item())

                # regression metrics in MW
                val_reg_abs_err_sum += float(abs_err.sum().item())
                val_reg_sq_err_sum += float(torch.square(pred_raw - true_raw).sum().item())
                val_reg_true_sum += float(true_raw.sum().item())
                val_reg_true_sq_sum += float(torch.square(true_raw).sum().item())
                nonzero_mask = true_raw != 0
                if bool(nonzero_mask.any().item()):
                    val_reg_mape_sum += float((abs_err[nonzero_mask] / torch.abs(true_raw[nonzero_mask])).sum().item())
                    val_reg_mape_count += int(nonzero_mask.sum().item())

                progress.set_description("val Loss: {:.4f}".format(
                    val_total_loss_sum / (j + 1)))

        # epoch-level metrics
        train_iou_mean = train_iou_sum / max(train_samples, 1)
        val_iou_mean = val_iou_sum / max(val_samples, 1)

        train_acc = train_cls_correct / max(train_samples, 1)
        val_acc = val_cls_correct / max(val_samples, 1)

        train_mae = train_reg_abs_err_sum / max(train_samples, 1)
        val_mae = val_reg_abs_err_sum / max(val_samples, 1)

        def r2_from_sums(sse, sum_y, sum_y2, n, eps=1e-12):
            if n <= 1:
                return float('nan')
            sst = float(sum_y2 - (sum_y * sum_y) / n)
            if abs(sst) < eps:
                return float('nan')
            return 1.0 - float(sse) / (sst + eps)

        train_r2 = r2_from_sums(train_reg_sq_err_sum, train_reg_true_sum, train_reg_true_sq_sum, train_samples)
        val_r2 = r2_from_sums(val_reg_sq_err_sum, val_reg_true_sum, val_reg_true_sq_sum, val_samples)

        train_mape = (train_reg_mape_sum / train_reg_mape_count) if train_reg_mape_count else float('nan')
        val_mape = (val_reg_mape_sum / val_reg_mape_count) if val_reg_mape_count else float('nan')

        # KPI/weight traces for Fig. 3
        train_kpi_seg_epoch = (train_kpi_seg_hits / train_samples) if train_samples else float('nan')
        train_kpi_reg_epoch = (train_kpi_reg_hits / train_samples) if train_samples else float('nan')
        train_kpi_cls_epoch = train_acc
        lambda_seg_mean = (train_lambda_seg_sum / max(i + 1, 1))
        lambda_reg_mean = (train_lambda_reg_sum / max(i + 1, 1))
        lambda_cls_mean = (train_lambda_cls_sum / max(i + 1, 1))

        append_row_to_csv(
            trace_csv_path,
            trace_fields,
            {
                'epoch': epoch + 1,
                'train_kpi_seg': train_kpi_seg_epoch,
                'train_kpi_reg': train_kpi_reg_epoch,
                'train_kpi_cls': train_kpi_cls_epoch,
                'ema_kpi_seg': float(ema_kpi_seg or 0.0),
                'ema_kpi_reg': float(ema_kpi_reg or 0.0),
                'ema_kpi_cls': float(ema_kpi_cls or 0.0),
                'lambda_seg_mean': lambda_seg_mean,
                'lambda_reg_mean': lambda_reg_mean,
                'lambda_cls_mean': lambda_cls_mean,
                'train_iou': train_iou_mean,
                'val_iou': val_iou_mean,
                'train_acc': train_acc,
                'val_acc': val_acc,
                'train_mae_mw': train_mae,
                'val_mae_mw': val_mae,
                'train_r2': train_r2,
                'val_r2': val_r2,
                'train_mape': train_mape,
                'val_mape': val_mape,
                'kpi_iou_threshold': kpi_iou_thr,
                'kpi_mae_threshold': kpi_mae_thr,
                'val_fraction': val_fraction,
                'val_split_seed': val_seed,
                'split_by_plant': split_by_plant,
                'loss_weighting': loss_weighting,
                'physics_guidance': bool(physics_guidance),
                'no_weather': bool(no_weather),
            },
        )

        print((
            "Epoch {:d}: "
            "train loss={:.3f} (seg={:.3f}, reg={:.3f}, cls={:.3f}), "
            "val loss={:.3f} (seg={:.3f}, reg={:.3f}, cls={:.3f}), "
            "IoU train/val={:.3f}/{:.3f}, acc train/val={:.3f}/{:.3f}, "
            "MAE(MW) train/val={:.1f}/{:.1f}, R2 train/val={:.3f}/{:.3f}, MAPE train/val={:.3f}/{:.3f}, "
            "EMA KPI(seg/reg/cls)={:.3f}/{:.3f}/{:.3f}, "
            "lambda(seg/reg/cls)={:.3f}/{:.3f}/{:.3f}").format(
            epoch + 1,
            train_total_loss_sum / max(i + 1, 1),
            train_seg_loss_sum / max(i + 1, 1),
            train_reg_loss_sum / max(i + 1, 1),
            train_cls_loss_sum / max(i + 1, 1),
            val_total_loss_sum / max(j + 1, 1),
            val_seg_loss_sum / max(j + 1, 1),
            val_reg_loss_sum / max(j + 1, 1),
            val_cls_loss_sum / max(j + 1, 1),
            train_iou_mean,
            val_iou_mean,
            train_acc,
            val_acc,
            train_mae,
            val_mae,
            train_r2,
            val_r2,
            train_mape,
            val_mape,
            float(ema_kpi_seg or 0.0),
            float(ema_kpi_reg or 0.0),
            float(ema_kpi_cls or 0.0),
            focal_kpi_weight(ema_kpi_seg or 1e-6, gamma=kpi_gamma),
            focal_kpi_weight(ema_kpi_reg or 1e-6, gamma=kpi_gamma),
            focal_kpi_weight(ema_kpi_cls or 1e-6, gamma=kpi_gamma),
        ))

        if val_iou_mean >= best_val_iou:
            best_val_iou = val_iou_mean
            # save model checkpoint
            torch.save(
                model.state_dict(),
                os.path.join(exp_out_dir, 'segmentation_checkpoints/ep{:0d}_lr{:.0e}_bs{:02d}_mo{:.1f}_{:03d}.model'.format(
                    params.ep, params.lr, params.bs, params.mo, epoch)))

        if val_mae <= best_reg_mae:
            best_reg_mae = val_mae
            # save model checkpoint
            torch.save(
                model.state_dict(),
                os.path.join(exp_out_dir, 'regression_checkpoints/ep{:0d}_lr{:.0e}_bs{:02d}_mo{:.1f}_{:03d}.model'.format(
                    params.ep, params.lr, params.bs, params.mo, epoch)))

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(
                model.state_dict(),
                os.path.join(exp_out_dir, 'classification_checkpoints/ep{:0d}_lr{:.0e}_bs{:02d}_mo{:.1f}_{:03d}.model'.format(
                    params.ep, params.lr, params.bs, params.mo, epoch)))

        # always write a resumable checkpoint after each epoch
        torch.save(
            {
                'epoch': epoch + 1,
                'model': model.state_dict(),
                'optimizer': opt.state_dict(),
                'best_reg_mae': best_reg_mae,
                'best_val_iou': best_val_iou,
                'best_val_acc': best_val_acc,
                'preprocessing_stats': serialize_preprocessing_stats(preprocessing_stats),
                'split_config': {
                    'val_fraction': val_fraction,
                    'val_split_seed': val_seed,
                    'split_by_plant': split_by_plant,
                },
            },
            os.path.join(exp_out_dir, 'last.pt'))


def main():
    # setup argument parser
    parser = argparse.ArgumentParser()
    parser.add_argument('-ep', '--epochs', dest='ep', type=int, default=300,
                        help='Number of epochs')
    parser.add_argument('-bs', '--batch-size', dest='bs', type=int, nargs='?',
                        default=32, help='Batch size')
    parser.add_argument('-lr', '--learning-rate', dest='lr', type=float,
                        nargs='?', default=0.01, help='Learning rate')
    parser.add_argument('-mo', '--momentum', dest='mo', type=float,
                        nargs='?', default=0.7, help='Momentum')
    parser.add_argument('-exp_name', '--exp-name', dest='exp_name', type=str,
                        default='default_experiment',
                        help='Name of experiment')
    parser.add_argument('-channels', '--channels', dest='channels', type=str,
                        default='0,1,2,3,4,5,6,7,8,9,10,11',
                        help='Channels')
    parser.add_argument('--datadir', type=str, default='images',
                        help='Path to the extracted image root.')
    parser.add_argument('--seglabeldir', type=str, default='segmentation_labels',
                        help='Path to the extracted segmentation label root.')
    parser.add_argument('--reg-file', type=str, default='labels.csv',
                        help='Path to the regression label CSV.')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                        help='Directory where checkpoints are written.')
    parser.add_argument('--num-workers', type=int, default=0,
                        help='Number of dataloader workers. Use 0 first on Windows.')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                        help='SGD weight decay (L2 regularization).')
    parser.add_argument('--class-weights', type=str, default=None,
                        help='Optional manual class weights for CrossEntropyLoss as 4 comma-separated floats: lignite,hard coal,gas,peat/oil.')
    parser.add_argument('--grad-clip-norm', type=float, default=0.0,
                        help='If >0, clip gradient norm to this value to improve stability.')
    parser.add_argument('--val-fraction', type=float, default=0.1,
                        help='Fraction of training plants (or observations) reserved for internal validation. Set 0 to disable.')
    parser.add_argument('--val-split-seed', type=int, default=42,
                        help='Deterministic split seed for internal validation.')
    parser.add_argument('--split-by-plant', dest='split_by_plant', action='store_true',
                        help='Split internal validation by power plant (lat/lon).')
    parser.add_argument('--split-by-observation', dest='split_by_plant', action='store_false',
                        help='Split internal validation by observation/filename instead of plant.')
    parser.set_defaults(split_by_plant=True)
    parser.add_argument('--trace-csv', type=str, default=None,
                        help='Optional path for KPI/weight trace CSV (Fig. 3). Defaults to <exp_out_dir>/task_traces.csv.')
    parser.add_argument('--physics-k1seg', type=float, default=0.5,
                        help='Physics guidance coefficient k1 for segmentation loss.')
    parser.add_argument('--physics-k2seg', type=float, default=0.5,
                        help='Physics guidance coefficient k2 for segmentation loss.')
    parser.add_argument('--physics-k1reg', type=float, default=0.5,
                        help='Physics guidance coefficient k1 for regression loss.')
    parser.add_argument('--physics-k2reg', type=float, default=0.5,
                        help='Physics guidance coefficient k2 for regression loss.')
    parser.add_argument('--no-physics-guidance', action='store_true',
                        help='Disable physics-guided loss scaling (Table II ablation).')
    parser.add_argument('--kpi-ema-alpha', type=float, default=0.8,
                        help='EMA coefficient alpha for KPI-based weighting.')
    parser.add_argument('--kpi-focal-gamma', type=float, default=1.0,
                        help='Focal gamma for KPI-based weighting.')
    parser.add_argument('--kpi-iou-threshold', type=float, default=0.7,
                        help='IoU threshold for segmentation KPI.')
    parser.add_argument('--kpi-mae-threshold', type=float, default=120.0,
                        help='MAE (MW) threshold for regression KPI.')
    parser.add_argument('--loss-weighting', type=str, default='dynamic',
                        choices=['dynamic', 'equal', 'manual'],
                        help='Loss weighting strategy (Table I): dynamic (paper), equal, or manual.')
    parser.add_argument('--lambda-seg', type=float, default=1.0,
                        help='Manual weight for segmentation loss (only when --loss-weighting manual).')
    parser.add_argument('--lambda-reg', type=float, default=1.0,
                        help='Manual weight for regression loss (only when --loss-weighting manual).')
    parser.add_argument('--lambda-cls', type=float, default=1.0,
                        help='Manual weight for classification loss (only when --loss-weighting manual).')
    parser.add_argument('--no-weather', action='store_true',
                        help='Zero-out weather inputs to the regression head (weather ablation).')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to a checkpoint to resume from (.pt for full state, .model for weights-only).')
    parser.add_argument('--start-epoch', type=int, default=0,
                        help='Epoch index to start from (0-based). For weights-only resumes, consider setting this.')

    args = parser.parse_args()

    channels = [int(c) for c in args.channels.split(',')]
    data_dir = resolve_input_dir(args.datadir, ('training', 'validation'))
    seglabel_dir = resolve_input_dir(args.seglabeldir, ('training', 'validation'))
    reg_file = resolve_input_file(args.reg_file)
    checkpoint_dir = resolve_output_dir(args.checkpoint_dir)

    print('images dir:', data_dir)
    print('segmentation dir:', seglabel_dir)
    print('labels file:', reg_file)
    print('checkpoint dir:', checkpoint_dir)

    model = MultiTaskModel(n_channels=len(channels), n_classes=1)
    model.to(device)

    # initialize optimizer
    # Paper implements L2 regularization as an explicit loss penalty term.
    # We therefore disable optimizer weight_decay to avoid double-counting.
    opt = optim.SGD(model.parameters(), lr=args.lr, momentum=args.mo, weight_decay=0.0)

    # run training
    train_model(
        model, args, opt, channels, datadir=str(data_dir), seglabeldir=str(seglabel_dir),
        reg_file=str(reg_file), checkpoint_dir=str(checkpoint_dir))


if __name__ == '__main__':
    main()
