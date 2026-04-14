import os
from pathlib import Path
import csv
import hashlib
import json
import pickle
import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm.autonotebook import tqdm
from torch.utils.data import DataLoader

import argparse

from RemoteSensingCO2Estimation.models.model_multitask import MultiTaskModel, device
print('running on...', device)

PROJECT_ROOT = Path(__file__).resolve().parent


CO2_FACTORS_AVG_T_PER_MWH = {
    # Based on Sec. IV-A4: average conversion factors from the paper
    # 0: lignite (brown coal), 1: hard coal
    0: 0.9,
    1: 0.6,
}


def stable_hash_to_unit_interval(text, *, seed=0):
    h = hashlib.sha1((str(seed) + '|' + str(text)).encode('utf-8')).hexdigest()
    return int(h[:8], 16) / 2**32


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
                return torch.load(str(path), map_location=map_location)
        raise


def maybe_makedirs_for_file(path):
    dir_path = os.path.dirname(path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)


def r2_from_sums(sse, sum_y, sum_y2, n, eps=1e-12):
    if n <= 1:
        return float('nan')
    sst = float(sum_y2 - (sum_y * sum_y) / n)
    if abs(sst) < eps:
        return float('nan')
    return 1.0 - float(sse) / (sst + eps)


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


def multi_acc(y_pred, y_test):
    y_pred_softmax = torch.log_softmax(y_pred, dim=1)
    _, y_pred_tags = torch.max(y_pred_softmax, dim=1)

    correct_pred = (y_pred_tags == y_test).float()
    acc = correct_pred.sum() / len(correct_pred)

    return acc


def compute_batch_iou(seg_logits, seg_targets, *, threshold=0.0, eps=1e-6):
    if seg_targets.ndim == 3:
        seg_targets = seg_targets.unsqueeze(1)

    pred = (seg_logits >= threshold)
    true = (seg_targets > 0.5)

    intersection = (pred & true).sum(dim=(1, 2, 3)).float()
    union = (pred | true).sum(dim=(1, 2, 3)).float()
    iou = intersection / (union + eps)
    iou = torch.where(union == 0, torch.ones_like(iou), iou)
    return iou


def eval_model(
    model,
    params,
    datadir,
    seglabeldir,
    reg_data,
    preprocessing_stats,
    channels,
    *,
    export_predictions_csv=None,
    export_metrics_json=None,
    co2_factors=None,
):
    """Wrapper function for model evaluation.
    :param model: model instance
    :param params: parameters
    :param datadir: path to satellite images
    :param seglabeldir: path to segmentation labels
    :param reg_file: path to csv file for regression"""
    from RemoteSensingCO2Estimation.dataset_multitask import (
        create_dataset,
        multitask_collate_fn,
        inverse_transform_gen_output,
        normalize_filename_key,
    )

    # create dataset
    data_val = create_dataset(
        datadir=str(datadir) + os.sep,
        seglabeldir=str(seglabeldir) + os.sep,
        reg_data=reg_data, mult=1, channels=channels,
        preprocessing='paper', preprocessing_stats=preprocessing_stats)

    if len(data_val) == 0:
        raise ValueError('Validation dataset is empty. Please verify the validation image, label, and CSV filename formats.')

    print('validation samples:', len(data_val))

    val_dl = DataLoader(data_val, batch_size=params.bs,
                        num_workers=params.num_workers,
                        pin_memory=torch.cuda.is_available(),
                        collate_fn=multitask_collate_fn)

    # define losses (losses operate on scaled targets; metrics are unscaled)
    loss_r = nn.L1Loss()

    class_counts = np.bincount(data_val.fossil_type, minlength=4)
    total = int(class_counts.sum())
    class_weights_np = np.zeros_like(class_counts, dtype=np.float32)
    nonzero = class_counts > 0
    class_weights_np[nonzero] = total / (len(class_counts) * class_counts[nonzero])
    class_weights = torch.tensor(class_weights_np, dtype=torch.float32, device=device)
    loss_c = nn.CrossEntropyLoss(weight=class_weights)

    loss_s = nn.BCEWithLogitsLoss()

    # Optional exports (open writer once)
    writer = None
    export_handle = None
    if export_predictions_csv:
        maybe_makedirs_for_file(export_predictions_csv)
        fieldnames = [
            'filename_key',
            'true_mw', 'pred_mw',
            'true_fuel_class', 'pred_fuel_class',
            'true_co2_tph', 'pred_co2_tph',
            'true_factor_t_per_mwh', 'pred_factor_t_per_mwh',
        ]
        export_handle = open(export_predictions_csv, 'w', newline='', encoding='utf-8')
        writer = csv.DictWriter(export_handle, fieldnames=fieldnames)
        writer.writeheader()

    co2_require_true_factor = bool(getattr(params, 'co2_require_true_factor', False))

    # CO2 accumulators
    co2_abs_err_sum = 0.0
    co2_sq_err_sum = 0.0
    co2_true_sum = 0.0
    co2_true_sq_sum = 0.0
    co2_count = 0

    # for optional plant-specific factors
    key_to_latlon = None
    if co2_factors is not None and 'filename_key' in reg_data.columns:
        latlon = list(zip(reg_data['lat'].round(5).astype(float), reg_data['lon'].round(5).astype(float)))
        key_to_latlon = dict(zip(reg_data['filename_key'].astype(str).tolist(), latlon))

    # evaluation
    model.eval()

    val_loss_total, val_bin_acc_total = 0.0, 0.0
    val_image_loss_total, val_gen_loss_total, val_bin_loss_total = 0.0, 0.0, 0.0

    val_samples = 0
    val_iou_sum = 0.0

    reg_abs_err_sum = 0.0
    reg_sq_err_sum = 0.0
    reg_true_sum = 0.0
    reg_true_sq_sum = 0.0
    reg_mape_sum = 0.0
    reg_mape_count = 0

    progress = tqdm(enumerate(val_dl), desc="val Loss: ",
                    total=len(val_dl))

    with torch.no_grad():
        for j, batch in progress:
            x = batch['img'].float().to(device)
            y = batch['fpt'].float().to(device)
            w = batch['weather'].float().to(device)
            e = batch['gen_output'].float().to(device)
            e_raw = batch.get('gen_output_raw', batch['gen_output']).float().to(device)
            t = batch['type'].long().to(device)

            batch_size = int(x.shape[0])
            val_samples += batch_size

            output, reg_output, logits = model(x, w)

            pred_fuel = torch.argmax(logits, dim=1)

            bin_acc = multi_acc(logits, t)
            val_bin_acc_total += bin_acc

            # losses (scaled)
            loss_image = loss_s(output, y.unsqueeze(dim=1))
            loss_bin = loss_c(logits, t)
            loss_gen = loss_r(reg_output, e.unsqueeze(dim=1))

            val_image_loss_total += loss_image.item()
            val_bin_loss_total += loss_bin.item()
            val_gen_loss_total += loss_gen.item()

            loss_epoch = loss_image + loss_gen + loss_bin
            val_loss_total += loss_epoch.item()

            # IoU (paper metric)
            iou = compute_batch_iou(output, y)
            val_iou_sum += float(iou.sum().item())

            # regression metrics on MW scale (paper)
            pred_raw = inverse_transform_gen_output(
                reg_output.squeeze(1),
                preprocessing_stats['gen_log_min'],
                preprocessing_stats['gen_log_max'],
            ).view(-1)
            true_raw = e_raw.view(-1)
            abs_err = torch.abs(pred_raw - true_raw)

            # CO2 conversion (paper Sec. IV-A4)
            imgfiles = batch.get('imgfile', None)
            for idx in range(int(true_raw.shape[0])):
                filename_key = None
                if imgfiles is not None:
                    filename_key = normalize_filename_key(imgfiles[idx])

                true_fuel = int(t[idx].item())
                pred_fuel_idx = int(pred_fuel[idx].item())

                pred_factor = CO2_FACTORS_AVG_T_PER_MWH.get(pred_fuel_idx, float('nan'))

                true_factor = float('nan')
                if co2_factors is not None and filename_key:
                    if 'by_key' in co2_factors and filename_key in co2_factors['by_key']:
                        true_factor = float(co2_factors['by_key'][filename_key])
                    elif key_to_latlon is not None and 'by_latlon' in co2_factors:
                        latlon = key_to_latlon.get(filename_key)
                        if latlon is not None and latlon in co2_factors['by_latlon']:
                            true_factor = float(co2_factors['by_latlon'][latlon])

                if (not np.isfinite(true_factor)) and (not (co2_require_true_factor and co2_factors is not None)):
                    true_factor = CO2_FACTORS_AVG_T_PER_MWH.get(true_fuel, float('nan'))

                true_mw = float(true_raw[idx].item())
                pred_mw = float(pred_raw[idx].item())

                true_co2 = true_mw * true_factor if np.isfinite(true_factor) else float('nan')
                pred_co2 = pred_mw * pred_factor if np.isfinite(pred_factor) else float('nan')

                if np.isfinite(true_co2) and np.isfinite(pred_co2):
                    err = pred_co2 - true_co2
                    co2_abs_err_sum += abs(err)
                    co2_sq_err_sum += err * err
                    co2_true_sum += true_co2
                    co2_true_sq_sum += true_co2 * true_co2
                    co2_count += 1

                if writer is not None:
                    writer.writerow(
                        {
                            'filename_key': filename_key,
                            'true_mw': true_mw,
                            'pred_mw': pred_mw,
                            'true_fuel_class': true_fuel,
                            'pred_fuel_class': pred_fuel_idx,
                            'true_co2_tph': true_co2,
                            'pred_co2_tph': pred_co2,
                            'true_factor_t_per_mwh': true_factor,
                            'pred_factor_t_per_mwh': pred_factor,
                        }
                    )

            reg_abs_err_sum += float(abs_err.sum().item())
            reg_sq_err_sum += float(torch.square(pred_raw - true_raw).sum().item())
            reg_true_sum += float(true_raw.sum().item())
            reg_true_sq_sum += float(torch.square(true_raw).sum().item())

            nonzero_mask = true_raw != 0
            if bool(nonzero_mask.any().item()):
                reg_mape_sum += float((abs_err[nonzero_mask] / torch.abs(true_raw[nonzero_mask])).sum().item())
                reg_mape_count += int(nonzero_mask.sum().item())

    iou_mean = val_iou_sum / max(val_samples, 1)
    mae = reg_abs_err_sum / max(val_samples, 1)
    rmse = float(np.sqrt(reg_sq_err_sum / max(val_samples, 1)))

    r2 = r2_from_sums(reg_sq_err_sum, reg_true_sum, reg_true_sq_sum, val_samples)
    mape = (reg_mape_sum / reg_mape_count) if reg_mape_count else float('nan')

    # CO2 evaluation (Sec. IV-A4 / V-B)
    co2_metrics = None
    if co2_count:
        co2_mae = co2_abs_err_sum / co2_count
        co2_rmse = float(np.sqrt(co2_sq_err_sum / co2_count))
        co2_r2 = r2_from_sums(co2_sq_err_sum, co2_true_sum, co2_true_sq_sum, co2_count)
        co2_metrics = {
            'samples': int(co2_count),
            'mae_tph': float(co2_mae),
            'rmse_tph': float(co2_rmse),
            'r2': float(co2_r2),
            'factors_avg_t_per_mwh': CO2_FACTORS_AVG_T_PER_MWH,
            'factors_source': (
                'plant_specific_only'
                if (co2_factors is not None and co2_require_true_factor)
                else ('plant_specific_with_fallback' if co2_factors is not None else 'avg_by_true_fuel')
            ),
        }

    # Optional exports
    if export_metrics_json:
        maybe_makedirs_for_file(export_metrics_json)
        with open(export_metrics_json, 'w', encoding='utf-8') as handle:
            json.dump(
                {
                    'split': getattr(params, 'split', None),
                    'samples': int(val_samples),
                    'loss_total': float(val_loss_total / (j + 1)),
                    'loss_seg': float(val_image_loss_total / (j + 1)),
                    'loss_reg': float(val_gen_loss_total / (j + 1)),
                    'loss_cls': float(val_bin_loss_total / (j + 1)),
                    'iou': float(iou_mean),
                    'acc': float(val_bin_acc_total / (j + 1)),
                    'mae_mw': float(mae),
                    'rmse_mw': float(rmse),
                    'r2': float(r2),
                    'mape': float(mape),
                    'co2': co2_metrics,
                },
                handle,
                indent=2,
            )

    print((
        "total loss={:.3f}, seg loss={:.3f}, reg loss={:.3f}, cls loss={:.3f}, "
        "IoU={:.3f}, cls acc={:.3f}, MAE(MW)={:.1f}, RMSE(MW)={:.1f}, R2={:.3f}, MAPE={:.3f}").format(
        val_loss_total / (j + 1),
        val_image_loss_total / (j + 1),
        val_gen_loss_total / (j + 1),
        val_bin_loss_total / (j + 1),
        iou_mean,
        val_bin_acc_total / (j + 1),
        mae,
        rmse,
        r2,
        mape,
    ))

    if co2_metrics is not None:
        print(
            "CO2: samples={:d}, MAE(t/h)={:.1f}, RMSE(t/h)={:.1f}, R2={:.3f} ({})".format(
                int(co2_metrics['samples']),
                float(co2_metrics['mae_tph']),
                float(co2_metrics['rmse_tph']),
                float(co2_metrics['r2']),
                str(co2_metrics.get('factors_source')),
            )
        )

    if export_handle is not None:
        export_handle.close()


def main():
    # setup argument parser
    parser = argparse.ArgumentParser()
    parser.add_argument('-bs', '--batch-size', dest='bs', type=int, nargs='?',
                        default=32, help='Batch size')
    parser.add_argument('-channels', '--channels', dest='channels', type=str,
                        default='0,1,2,3,4,5,6,7,8,9,10,11',
                        help='Channels')
    parser.add_argument('--datadir', type=str, default='images',
                        help='Path to the extracted image root.')
    parser.add_argument('--seglabeldir', type=str, default='segmentation_labels',
                        help='Path to the extracted segmentation label root.')
    parser.add_argument('--reg-file', type=str, default='labels.csv',
                        help='Path to the regression label CSV.')
    parser.add_argument('--split', type=str, default='validation',
                        help="Split path relative to the roots (e.g. 'validation', 'training/120x120').")
    parser.add_argument('--checkpoint-path', type=str, required=True,
                        help='Path to a trained checkpoint file.')
    parser.add_argument('--num-workers', type=int, default=0,
                        help='Number of dataloader workers. Use 0 first on Windows.')
    parser.add_argument('--export-predictions-csv', type=str, default=None,
                        help='Optional CSV path to export per-sample predictions for scatter plots.')
    parser.add_argument('--export-metrics-json', type=str, default=None,
                        help='Optional JSON path to export aggregate metrics.')
    parser.add_argument('--co2-factors-file', type=str, default=None,
                        help='Optional CSV with plant-specific CO2 factors (tCO2/MWh) for ground-truth CO2 evaluation.')
    parser.add_argument('--co2-require-true-factor', action='store_true',
                        help='If set (and --co2-factors-file is provided), only compute CO2 metrics for samples with a known plant-specific factor (paper protocol).')
    parser.add_argument('--val-fraction', type=float, default=0.1,
                        help='Internal validation fraction used when recomputing preprocessing stats (only needed for weights-only checkpoints).')
    parser.add_argument('--val-split-seed', type=int, default=42,
                        help='Deterministic split seed used when recomputing preprocessing stats.')
    parser.add_argument('--split-by-plant', dest='split_by_plant', action='store_true',
                        help='Split internal validation by plant lat/lon when recomputing preprocessing stats.')
    parser.add_argument('--split-by-observation', dest='split_by_plant', action='store_false',
                        help='Split internal validation by observation/filename when recomputing preprocessing stats.')
    parser.set_defaults(split_by_plant=True)
    args = parser.parse_args()

    from RemoteSensingCO2Estimation.dataset_multitask import (
        compute_preprocessing_stats,
        normalize_filename_key,
        collect_image_filename_keys,
    )

    channels = [int(c) for c in args.channels.split(',')]
    data_root = resolve_input_dir(args.datadir, ('training', 'validation'))
    seg_root = resolve_input_dir(args.seglabeldir, ('training', 'validation'))
    reg_file = resolve_input_file(args.reg_file)
    checkpoint_path = resolve_input_file(args.checkpoint_path)

    reg_data = pd.read_csv(reg_file)
    reg_data = reg_data.copy()
    reg_data['filename_key'] = reg_data['filename'].apply(lambda name: normalize_filename_key(name))

    print('images root:', data_root)
    print('segmentation root:', seg_root)
    print('labels file:', reg_file)
    print('checkpoint:', checkpoint_path)
    print('split:', args.split)

    model = MultiTaskModel(n_channels=len(channels), n_classes=1)
    model.to(device)

    checkpoint_obj = torch_load_checkpoint(checkpoint_path, map_location=device)
    if isinstance(checkpoint_obj, dict) and 'model' in checkpoint_obj:
        model.load_state_dict(checkpoint_obj['model'])
    else:
        model.load_state_dict(checkpoint_obj)
    model.to(device)

    # Refuse to evaluate numerically-corrupt checkpoints (would yield NaN metrics).
    for name, param in model.named_parameters():
        if not torch.isfinite(param).all().item():
            raise ValueError(
                f'Checkpoint contains non-finite (NaN/Inf) weights at: {name}. '
                'Re-train with a lower learning rate and/or gradient clipping.')

    # Preprocessing stats: prefer those saved by training in last.pt (train-only)
    preprocessing_stats = None
    if isinstance(checkpoint_obj, dict) and 'preprocessing_stats' in checkpoint_obj:
        preprocessing_stats = checkpoint_obj['preprocessing_stats']

    if preprocessing_stats is None:
        # Recompute strict train-only preprocessing stats (needed for weights-only checkpoints)
        train_dir_120 = data_root / 'training' / '120x120'
        train_dir_300 = data_root / 'training' / '300x300'
        train_keys_all = set()
        if train_dir_120.is_dir():
            train_keys_all |= collect_image_filename_keys(str(train_dir_120))
        if train_dir_300.is_dir():
            train_keys_all |= collect_image_filename_keys(str(train_dir_300))

        val_fraction = float(args.val_fraction or 0.0)
        val_seed = int(args.val_split_seed or 0)
        split_by_plant = bool(args.split_by_plant)

        train_keys = set(train_keys_all)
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
                train_rows_split = train_rows[~train_rows['plant_id'].isin(val_plants)]
                train_keys = set(train_rows_split['filename_key'].unique().tolist())
            else:
                val_keys = {
                    key for key in train_keys_all
                    if stable_hash_to_unit_interval(key, seed=val_seed) < val_fraction
                }
                train_keys = set(train_keys_all) - set(val_keys)

        stats_reg = reg_data[reg_data['filename_key'].isin(train_keys)].copy()
        preprocessing_stats = compute_preprocessing_stats(stats_reg)

    # CO2 factors (optional)
    co2_factors = None
    if args.co2_factors_file:
        factors_path = resolve_input_file(args.co2_factors_file)
        factors_df = pd.read_csv(factors_path)
        by_key = None
        by_latlon = None
        if 'filename_key' in factors_df.columns:
            by_key = {
                str(row['filename_key']): float(row['factor_t_per_mwh'])
                for _, row in factors_df.iterrows()
                if 'factor_t_per_mwh' in factors_df.columns
            }
        if 'lat' in factors_df.columns and 'lon' in factors_df.columns:
            col = 'factor_t_per_mwh' if 'factor_t_per_mwh' in factors_df.columns else None
            if col:
                by_latlon = {
                    (round(float(row['lat']), 5), round(float(row['lon']), 5)): float(row[col])
                    for _, row in factors_df.iterrows()
                }
        co2_factors = {
            'by_key': by_key or {},
            'by_latlon': by_latlon or {},
        }

    eval_img_dir = (data_root / args.split).resolve()
    eval_seg_dir = (seg_root / args.split).resolve()
    if not eval_img_dir.is_dir():
        raise FileNotFoundError(f"Split image dir not found: {eval_img_dir}")
    if not eval_seg_dir.is_dir():
        raise FileNotFoundError(f"Split seglabel dir not found: {eval_seg_dir}")

    # attach split to params for export
    setattr(args, 'split', args.split)

    # evaluate model
    eval_model(
        model,
        args,
        datadir=eval_img_dir,
        seglabeldir=eval_seg_dir,
        reg_data=reg_data,
        preprocessing_stats=preprocessing_stats,
        channels=channels,
        export_predictions_csv=args.export_predictions_csv,
        export_metrics_json=args.export_metrics_json,
        co2_factors=co2_factors,
    )


if __name__ == '__main__':
    main()
