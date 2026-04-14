import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from RemoteSensingCO2Estimation.dataset_multitask import (
        create_dataset,
        inverse_transform_gen_output,
        normalize_filename_key,
    )
    from RemoteSensingCO2Estimation.models.model_multitask import MultiTaskModel, device
except ModuleNotFoundError:
    # Allows running as a script from inside the package folder, e.g.
    # `python RemoteSensingCO2Estimation/make_paper_outputs.py ...`
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))
    from RemoteSensingCO2Estimation.dataset_multitask import (
        create_dataset,
        inverse_transform_gen_output,
        normalize_filename_key,
    )
    from RemoteSensingCO2Estimation.models.model_multitask import MultiTaskModel, device


def torch_load_checkpoint(path, *, map_location):
    """Load a checkpoint across PyTorch versions."""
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


FUEL_CLASS_NAMES = {
    0: 'lignite',
    1: 'hard_coal',
    2: 'gas',
    3: 'peat_oil',
}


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


def plot_confusion_matrix(true_labels, pred_labels, *, class_names, out_png: Path):
    true_labels = np.asarray(true_labels, dtype=np.int64)
    pred_labels = np.asarray(pred_labels, dtype=np.int64)

    n_classes = len(class_names)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(true_labels, pred_labels):
        if 0 <= int(t) < n_classes and 0 <= int(p) < n_classes:
            cm[int(t), int(p)] += 1

    fig, ax = plt.subplots(1, 1, figsize=(7, 6))
    im = ax.imshow(cm, cmap='Blues')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xlabel('Predicted class')
    ax.set_ylabel('True class')
    ax.set_title('Fuel type confusion matrix')

    ax.set_xticks(np.arange(n_classes))
    ax.set_yticks(np.arange(n_classes))
    ax.set_xticklabels(class_names, rotation=30, ha='right')
    ax.set_yticklabels(class_names)

    # annotate counts
    for i in range(n_classes):
        for j in range(n_classes):
            ax.text(j, i, str(int(cm[i, j])), ha='center', va='center', fontsize=9)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

    return cm


def classification_report_table(true_labels, pred_labels, *, class_names):
    true_labels = np.asarray(true_labels, dtype=np.int64)
    pred_labels = np.asarray(pred_labels, dtype=np.int64)
    n_classes = len(class_names)
    rows = []
    total = int(true_labels.size)

    for c in range(n_classes):
        tp = int(np.sum((true_labels == c) & (pred_labels == c)))
        fp = int(np.sum((true_labels != c) & (pred_labels == c)))
        fn = int(np.sum((true_labels == c) & (pred_labels != c)))
        support = int(np.sum(true_labels == c))

        precision = tp / (tp + fp) if (tp + fp) else float('nan')
        recall = tp / (tp + fn) if (tp + fn) else float('nan')
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else float('nan')

        rows.append(
            {
                'class_id': c,
                'class_name': class_names[c],
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'support': support,
            }
        )

    # Overall accuracy
    acc = float(np.mean(true_labels == pred_labels)) if total else float('nan')
    rows.append({'class_id': -1, 'class_name': 'accuracy', 'precision': acc, 'recall': acc, 'f1': acc, 'support': total})

    return pd.DataFrame(rows)


def plot_regression_residuals(true_vals, pred_vals, *, out_png: Path, title: str, xlabel: str):
    true_vals = np.asarray(true_vals, dtype=np.float64)
    pred_vals = np.asarray(pred_vals, dtype=np.float64)
    finite = np.isfinite(true_vals) & np.isfinite(pred_vals)
    true_vals = true_vals[finite]
    pred_vals = pred_vals[finite]
    resid = pred_vals - true_vals

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.scatter(true_vals, resid, s=10, alpha=0.5)
    ax.axhline(0.0, color='black', linewidth=1, alpha=0.7)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Residual (pred - true)')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_error_hist(errors, *, out_png: Path, title: str, xlabel: str):
    errors = np.asarray(errors, dtype=np.float64)
    errors = errors[np.isfinite(errors)]

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.hist(errors, bins=30, alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Count')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def compute_segmentation_iou_distribution(
    *,
    checkpoint_path: Path,
    datadir: Path,
    seglabeldir: Path,
    reg_file: Path,
    channels,
    batch_size: int = 16,
):
    from torch.utils.data import DataLoader
    from RemoteSensingCO2Estimation.dataset_multitask import multitask_collate_fn

    reg_data = pd.read_csv(reg_file)
    ckpt = torch_load_checkpoint(checkpoint_path, map_location=device)
    if not (isinstance(ckpt, dict) and 'model' in ckpt):
        raise ValueError('Expected a training-style .pt checkpoint (dict with model/optimizer/etc).')

    preprocessing_stats = ckpt.get('preprocessing_stats', None)
    if preprocessing_stats is None:
        raise ValueError('Checkpoint missing preprocessing_stats.')

    model = MultiTaskModel(n_channels=len(channels), n_classes=1)
    model.load_state_dict(ckpt['model'])
    model.to(device)
    model.eval()

    ds = create_dataset(
        datadir=str(datadir) + os.sep,
        seglabeldir=str(seglabeldir) + os.sep,
        reg_data=reg_data,
        mult=1,
        channels=channels,
        preprocessing='paper',
        preprocessing_stats=preprocessing_stats,
    )

    dl = DataLoader(ds, batch_size=int(batch_size), shuffle=False, num_workers=0, collate_fn=multitask_collate_fn)
    ious = []
    keys = []
    with torch.no_grad():
        for batch in dl:
            x = batch['img'].float().to(device)
            w = batch['weather'].float().to(device)
            y = batch['fpt'].float().to(device)
            seg_logits, _, _ = model(x, w)
            batch_iou = compute_batch_iou(seg_logits, y)
            ious.extend(batch_iou.detach().cpu().numpy().astype(np.float64).tolist())
            imgfiles = batch.get('imgfile', None)
            if imgfiles is not None:
                keys.extend([normalize_filename_key(v) for v in imgfiles])
            else:
                keys.extend([''] * int(batch_iou.shape[0]))

    return pd.DataFrame({'filename_key': keys, 'iou': ious})


def r2_numpy(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.size == 0:
        return float('nan')
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    mean = float(np.mean(y_true))
    ss_tot = float(np.sum((y_true - mean) ** 2))
    if ss_tot <= 0:
        return float('nan')
    return 1.0 - (ss_res / ss_tot)


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.size == 0:
        return {
            'samples': 0,
            'mae': float('nan'),
            'rmse': float('nan'),
            'r2': float('nan'),
        }
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    r2 = float(r2_numpy(y_true, y_pred))
    return {
        'samples': int(y_true.size),
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
    }


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def save_kv_table(data: dict, out_csv: Path):
    rows = []
    for key, value in data.items():
        if isinstance(value, (dict, list)):
            value = json.dumps(value)
        rows.append({'key': key, 'value': value})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)


def plot_task_traces(trace_csv: Path, out_png: Path):
    df = pd.read_csv(trace_csv)
    if 'epoch' not in df.columns:
        raise ValueError('task traces CSV missing epoch column')

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # EMA KPIs
    for col, label in [
        ('ema_kpi_seg', 'EMA KPI seg'),
        ('ema_kpi_reg', 'EMA KPI reg'),
        ('ema_kpi_cls', 'EMA KPI cls'),
    ]:
        if col in df.columns:
            axes[0].plot(df['epoch'], df[col], label=label)
    axes[0].set_ylabel('KPI (EMA)')
    axes[0].set_title('Fig. 3-style: KPI-based dynamic weighting')
    axes[0].legend(loc='best')
    axes[0].grid(True, alpha=0.3)

    # Lambdas
    for col, label in [
        ('lambda_seg_mean', 'lambda seg'),
        ('lambda_reg_mean', 'lambda reg'),
        ('lambda_cls_mean', 'lambda cls'),
    ]:
        if col in df.columns:
            axes[1].plot(df['epoch'], df[col], label=label)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss weight')
    axes[1].legend(loc='best')
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _scatter(ax, x, y, *, title, xlabel, ylabel):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]

    ax.scatter(x, y, s=10, alpha=0.6)
    if x.size:
        lo = float(min(x.min(), y.min()))
        hi = float(max(x.max(), y.max()))
        ax.plot([lo, hi], [lo, hi], linestyle='--', linewidth=1, color='black', alpha=0.6)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)

    m = regression_metrics(x, y)
    ax.set_title(f"{title}\nMAE={m['mae']:.2f}, RMSE={m['rmse']:.2f}, R2={m['r2']:.3f} (n={m['samples']})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)


def plot_power_scatter(predictions_csv: Path, out_png: Path):
    df = pd.read_csv(predictions_csv)
    if 'true_mw' not in df.columns or 'pred_mw' not in df.columns:
        raise ValueError('predictions CSV missing true_mw/pred_mw columns')

    fig, ax = plt.subplots(1, 1, figsize=(7, 7))
    _scatter(
        ax,
        df['true_mw'].to_numpy(),
        df['pred_mw'].to_numpy(),
        title='Fig. 5-style: Power generation (MW) scatter',
        xlabel='True power (MW)',
        ylabel='Predicted power (MW)',
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_co2_scatter(predictions_csv: Path, out_png: Path):
    df = pd.read_csv(predictions_csv)
    if 'true_co2_tph' not in df.columns or 'pred_co2_tph' not in df.columns:
        raise ValueError('predictions CSV missing true_co2_tph/pred_co2_tph columns')

    x = df['true_co2_tph'].to_numpy(dtype=np.float64)
    y = df['pred_co2_tph'].to_numpy(dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    if not bool(np.any(finite)):
        raise ValueError('No finite CO2 values to plot (need lignite/hard-coal samples and factors).')

    fig, ax = plt.subplots(1, 1, figsize=(7, 7))
    _scatter(
        ax,
        x,
        y,
        title='Fig. 6-style: CO2 emissions (t/h) scatter',
        xlabel='True CO2 (t/h)',
        ylabel='Predicted CO2 (t/h)',
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _get_rgb_from_tensor(x_chw: np.ndarray, channels_selected):
    """Convert CxHxW (paper-preprocessed [0,1]) to HxWx3 RGB for display."""
    # Desired indices in the *pre-selection* band list: [1,2,3,4,5,6,7,8,9,10,12,13]
    # RGB uses bands 4,3,2 -> positions 3,2,1.
    desired = [3, 2, 1]
    positions = []
    for d in desired:
        if d in channels_selected:
            positions.append(int(list(channels_selected).index(d)))
    if len(positions) != 3:
        positions = [0, 1, 2] if x_chw.shape[0] >= 3 else [0, 0, 0]

    rgb = np.stack([x_chw[positions[0]], x_chw[positions[1]], x_chw[positions[2]]], axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0)
    return rgb


def _inverse_gen_output_torch(gen_scaled, *, gen_log_min, gen_log_max):
    # gen_scaled in [0,1]
    scale = (gen_log_max - gen_log_min)
    gen_log = gen_scaled * scale + gen_log_min
    return torch.expm1(gen_log)


def generate_fig8_qualitative(
    *,
    checkpoint_path: Path,
    datadir: Path,
    seglabeldir: Path,
    reg_file: Path,
    channels,
    out_png: Path,
    num_samples: int = 6,
    seed: int = 0,
):
    reg_data = pd.read_csv(reg_file)

    ckpt = torch_load_checkpoint(checkpoint_path, map_location=device)
    if not (isinstance(ckpt, dict) and 'model' in ckpt):
        raise ValueError('Expected a training-style .pt checkpoint (dict with model/optimizer/etc).')

    preprocessing_stats = ckpt.get('preprocessing_stats', None)
    if preprocessing_stats is None:
        raise ValueError('Checkpoint missing preprocessing_stats; re-run training with the updated scripts.')

    model = MultiTaskModel(n_channels=len(channels), n_classes=1)
    model.load_state_dict(ckpt['model'])
    model.to(device)
    model.eval()

    ds = create_dataset(
        datadir=str(datadir) + os.sep,
        seglabeldir=str(seglabeldir) + os.sep,
        reg_data=reg_data,
        mult=1,
        channels=channels,
        preprocessing='paper',
        preprocessing_stats=preprocessing_stats,
    )

    if len(ds) == 0:
        raise ValueError('Validation dataset is empty for qualitative plot.')

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(ds), size=min(num_samples, len(ds)), replace=False)

    gen_log_min = float(preprocessing_stats['gen_log_min'])
    gen_log_max = float(preprocessing_stats['gen_log_max'])

    fig, axes = plt.subplots(len(indices), 3, figsize=(12, 3 * len(indices)))
    if len(indices) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, idx in enumerate(indices):
        sample = ds[int(idx)]

        x = sample['img'].float().unsqueeze(0).to(device)
        w = torch.as_tensor(sample['weather']).float().unsqueeze(0).to(device)
        true_mask = sample['fpt'].numpy().astype(np.float32)
        true_scaled = float(sample['gen_output'].item())
        true_mw = float(inverse_transform_gen_output(true_scaled, gen_log_min, gen_log_max))
        true_fuel = int(sample['type'].item())

        with torch.no_grad():
            seg_logits, reg_scaled, cls_logits = model(x, w)
            pred_mask = (seg_logits.squeeze(0).squeeze(0) > 0.0).float().cpu().numpy()
            pred_scaled = float(reg_scaled.squeeze(0).squeeze(0).cpu().item())
            pred_mw = float(inverse_transform_gen_output(pred_scaled, gen_log_min, gen_log_max))
            pred_fuel = int(torch.argmax(cls_logits, dim=1).cpu().item())

        rgb = _get_rgb_from_tensor(sample['img'].numpy(), channels)

        ax0, ax1, ax2 = axes[row]
        ax0.imshow(rgb)
        ax0.set_title(f"RGB | key={normalize_filename_key(sample['imgfile'])}")
        ax0.axis('off')

        ax1.imshow(rgb)
        ax1.imshow(true_mask, cmap='Reds', alpha=0.5)
        ax1.set_title(
            f"GT mask | fuel={FUEL_CLASS_NAMES.get(true_fuel,true_fuel)} | MW={true_mw:.0f}"
        )
        ax1.axis('off')

        ax2.imshow(rgb)
        ax2.imshow(pred_mask, cmap='Blues', alpha=0.5)
        ax2.set_title(
            f"Pred mask | fuel={FUEL_CLASS_NAMES.get(pred_fuel,pred_fuel)} | MW={pred_mw:.0f}"
        )
        ax2.axis('off')

    fig.suptitle('Fig. 8-style qualitative: RGB + plume mask (GT vs Pred)', y=1.01)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)


def generate_fig7_smoothgrad(
    *,
    checkpoint_path: Path,
    datadir: Path,
    seglabeldir: Path,
    reg_file: Path,
    channels,
    out_png: Path,
    num_samples: int = 4,
    n_noise: int = 15,
    noise_std: float = 0.10,
    seed: int = 0,
):
    reg_data = pd.read_csv(reg_file)

    ckpt = torch_load_checkpoint(checkpoint_path, map_location=device)
    if not (isinstance(ckpt, dict) and 'model' in ckpt):
        raise ValueError('Expected a training-style .pt checkpoint (dict with model/optimizer/etc).')

    preprocessing_stats = ckpt.get('preprocessing_stats', None)
    if preprocessing_stats is None:
        raise ValueError('Checkpoint missing preprocessing_stats; re-run training with the updated scripts.')

    gen_log_min = float(preprocessing_stats['gen_log_min'])
    gen_log_max = float(preprocessing_stats['gen_log_max'])

    model = MultiTaskModel(n_channels=len(channels), n_classes=1)
    model.load_state_dict(ckpt['model'])
    model.to(device)
    model.eval()

    ds = create_dataset(
        datadir=str(datadir) + os.sep,
        seglabeldir=str(seglabeldir) + os.sep,
        reg_data=reg_data,
        mult=1,
        channels=channels,
        preprocessing='paper',
        preprocessing_stats=preprocessing_stats,
    )

    if len(ds) == 0:
        raise ValueError('Validation dataset is empty for SmoothGrad plot.')

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(ds), size=min(num_samples, len(ds)), replace=False)

    fig, axes = plt.subplots(len(indices), 2, figsize=(10, 3 * len(indices)))
    if len(indices) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, idx in enumerate(indices):
        sample = ds[int(idx)]

        base_x = sample['img'].float().unsqueeze(0).to(device)
        w = torch.as_tensor(sample['weather']).float().unsqueeze(0).to(device)

        grad_acc = None
        for k in range(int(n_noise)):
            noise = torch.randn_like(base_x) * float(noise_std)
            x = torch.clamp(base_x + noise, 0.0, 1.0).detach()
            x.requires_grad_(True)

            seg_logits, reg_scaled, cls_logits = model(x, w)
            reg_mw = _inverse_gen_output_torch(reg_scaled.squeeze(), gen_log_min=gen_log_min, gen_log_max=gen_log_max)
            loss = reg_mw
            model.zero_grad(set_to_none=True)
            if x.grad is not None:
                x.grad.zero_()
            loss.backward(retain_graph=False)

            grad = x.grad.detach().abs().sum(dim=1).squeeze(0)  # HxW
            if grad_acc is None:
                grad_acc = grad
            else:
                grad_acc = grad_acc + grad

        grad_map = (grad_acc / float(n_noise)).cpu().numpy()
        grad_map = grad_map - np.nanmin(grad_map)
        denom = float(np.nanmax(grad_map) - np.nanmin(grad_map))
        if denom > 0:
            grad_map = grad_map / denom

        rgb = _get_rgb_from_tensor(sample['img'].numpy(), channels)

        ax0, ax1 = axes[row]
        ax0.imshow(rgb)
        ax0.set_title('RGB')
        ax0.axis('off')

        ax1.imshow(rgb)
        ax1.imshow(grad_map, cmap='magma', alpha=0.55)
        ax1.set_title(f"SmoothGrad (regression) | key={normalize_filename_key(sample['imgfile'])}")
        ax1.axis('off')

    fig.suptitle('Fig. 7-style: SmoothGrad sensitivity maps (regression head)', y=1.01)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp-dir', type=str, required=True, help='Experiment output directory (contains last.pt and task_traces.csv).')

    parser.add_argument('--datadir', type=str, default='climate-data/images', help='Images root (expects training/validation under it).')
    parser.add_argument('--seglabeldir', type=str, default='climate-data/segmentation_labels', help='Segmentation labels root (expects training/validation under it).')
    parser.add_argument('--reg-file', type=str, default='climate-data/labels.csv', help='labels.csv path.')
    parser.add_argument('--split', type=str, default='validation', help='Split under datadir/seglabeldir (default: validation).')

    parser.add_argument('--channels', type=str, default='0,1,2,3,4,5,6,7,8,9,10,11', help='Channel indices into [1,2,3,4,5,6,7,8,9,10,12,13].')

    parser.add_argument('--qualitative-samples', type=int, default=6, help='Number of samples for Fig. 8 qualitative grid.')
    parser.add_argument('--smoothgrad-samples', type=int, default=4, help='Number of samples for Fig. 7 SmoothGrad grid.')
    parser.add_argument('--smoothgrad-n', type=int, default=15, help='Noise samples for SmoothGrad.')
    parser.add_argument('--smoothgrad-std', type=float, default=0.10, help='Noise std for SmoothGrad in normalized [0,1] input space.')
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir).resolve()
    checkpoint_path = exp_dir / 'last.pt'
    trace_csv = exp_dir / 'task_traces.csv'

    eval_dir = exp_dir / 'eval'
    predictions_csv = eval_dir / f'{args.split}_predictions.csv'
    metrics_json = eval_dir / f'{args.split}_metrics.json'

    figures_dir = exp_dir / 'paper_figures'
    tables_dir = exp_dir / 'paper_tables'
    ensure_dir(figures_dir)
    ensure_dir(tables_dir)
    ensure_dir(eval_dir)

    # 1) Fig. 3 from training traces
    if trace_csv.exists():
        plot_task_traces(trace_csv, figures_dir / 'fig3_task_traces.png')
    else:
        print(f'WARNING: missing task traces at {trace_csv}')

    # 2) Tables from metrics.json (if present)
    if metrics_json.exists():
        metrics = json.loads(metrics_json.read_text(encoding='utf-8'))
        save_kv_table(metrics, tables_dir / f'{args.split}_metrics_kv.csv')
    else:
        print(f'NOTE: metrics json not found yet at {metrics_json} (run eval first)')

    # 3) Fig. 5/6 from predictions.csv (if present)
    if predictions_csv.exists():
        plot_power_scatter(predictions_csv, figures_dir / 'fig5_power_scatter.png')
        try:
            plot_co2_scatter(predictions_csv, figures_dir / 'fig6_co2_scatter.png')
        except Exception as exc:
            print(f'NOTE: CO2 scatter skipped: {exc}')

        # Additional plots/tables (not in-paper exact; useful diagnostics)
        pred_df = pd.read_csv(predictions_csv)

        # Confusion matrix + classification report
        if {'true_fuel_class', 'pred_fuel_class'}.issubset(set(pred_df.columns)):
            class_names = [FUEL_CLASS_NAMES.get(i, str(i)) for i in range(4)]
            cm = plot_confusion_matrix(
                pred_df['true_fuel_class'].to_numpy(dtype=np.int64),
                pred_df['pred_fuel_class'].to_numpy(dtype=np.int64),
                class_names=class_names,
                out_png=figures_dir / 'fig_cls_confusion_matrix.png',
            )
            pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
                tables_dir / f'{args.split}_confusion_matrix.csv'
            )
            report_df = classification_report_table(
                pred_df['true_fuel_class'].to_numpy(dtype=np.int64),
                pred_df['pred_fuel_class'].to_numpy(dtype=np.int64),
                class_names=class_names,
            )
            report_df.to_csv(tables_dir / f'{args.split}_classification_report.csv', index=False)

        # Regression residuals / error histogram (MW)
        if {'true_mw', 'pred_mw'}.issubset(set(pred_df.columns)):
            true_mw = pred_df['true_mw'].to_numpy(dtype=np.float64)
            pred_mw = pred_df['pred_mw'].to_numpy(dtype=np.float64)
            err_mw = pred_mw - true_mw
            plot_regression_residuals(
                true_mw,
                pred_mw,
                out_png=figures_dir / 'fig_reg_residuals_mw.png',
                title='Power regression residuals vs true MW',
                xlabel='True power (MW)',
            )
            plot_error_hist(
                err_mw,
                out_png=figures_dir / 'fig_reg_error_hist_mw.png',
                title='Power regression error histogram',
                xlabel='Error (MW) = pred - true',
            )

            # Per-fuel regression MAE table (by true class)
            if {'true_fuel_class', 'pred_fuel_class'}.issubset(set(pred_df.columns)):
                true_cls = pred_df['true_fuel_class'].to_numpy(dtype=np.int64)
                rows = []
                for c in range(4):
                    mask = (true_cls == c)
                    if not bool(np.any(mask)):
                        continue
                    y_t = true_mw[mask]
                    y_p = pred_mw[mask]
                    finite = np.isfinite(y_t) & np.isfinite(y_p)
                    mae = float(np.mean(np.abs(y_p[finite] - y_t[finite]))) if bool(np.any(finite)) else float('nan')
                    rows.append(
                        {
                            'true_fuel_class': int(c),
                            'true_fuel_name': FUEL_CLASS_NAMES.get(c, str(c)),
                            'samples': int(np.sum(mask)),
                            'mae_mw': mae,
                        }
                    )
                if rows:
                    pd.DataFrame(rows).to_csv(tables_dir / f'{args.split}_regression_by_true_fuel.csv', index=False)

        # CO2 residual/error histogram (if present)
        if {'true_co2_tph', 'pred_co2_tph'}.issubset(set(pred_df.columns)):
            true_co2 = pred_df['true_co2_tph'].to_numpy(dtype=np.float64)
            pred_co2 = pred_df['pred_co2_tph'].to_numpy(dtype=np.float64)
            finite = np.isfinite(true_co2) & np.isfinite(pred_co2)
            if bool(np.any(finite)):
                plot_regression_residuals(
                    true_co2[finite],
                    pred_co2[finite],
                    out_png=figures_dir / 'fig_co2_residuals_tph.png',
                    title='CO2 residuals vs true t/h',
                    xlabel='True CO2 (t/h)',
                )
                plot_error_hist(
                    pred_co2[finite] - true_co2[finite],
                    out_png=figures_dir / 'fig_co2_error_hist_tph.png',
                    title='CO2 error histogram',
                    xlabel='Error (t/h) = pred - true',
                )
    else:
        print(f'NOTE: predictions csv not found yet at {predictions_csv} (run eval first)')

    # 4) Fig. 7/8 qualitative from checkpoint + dataset
    if not checkpoint_path.exists():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')

    channels = [int(c) for c in args.channels.split(',') if c.strip()]

    data_root = Path(args.datadir).resolve()
    seg_root = Path(args.seglabeldir).resolve()
    reg_file = Path(args.reg_file).resolve()

    datadir = (data_root / args.split).resolve()
    seglabeldir = (seg_root / args.split).resolve()

    generate_fig8_qualitative(
        checkpoint_path=checkpoint_path,
        datadir=datadir,
        seglabeldir=seglabeldir,
        reg_file=reg_file,
        channels=channels,
        out_png=figures_dir / 'fig8_qualitative.png',
        num_samples=int(args.qualitative_samples),
        seed=0,
    )

    generate_fig7_smoothgrad(
        checkpoint_path=checkpoint_path,
        datadir=datadir,
        seglabeldir=seglabeldir,
        reg_file=reg_file,
        channels=channels,
        out_png=figures_dir / 'fig7_smoothgrad.png',
        num_samples=int(args.smoothgrad_samples),
        n_noise=int(args.smoothgrad_n),
        noise_std=float(args.smoothgrad_std),
        seed=0,
    )

    # 5) Segmentation IoU distribution over the whole split
    try:
        iou_df = compute_segmentation_iou_distribution(
            checkpoint_path=checkpoint_path,
            datadir=datadir,
            seglabeldir=seglabeldir,
            reg_file=reg_file,
            channels=channels,
            batch_size=16,
        )
        iou_df.to_csv(tables_dir / f'{args.split}_segmentation_iou_per_sample.csv', index=False)

        vals = iou_df['iou'].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        summary = {
            'samples': int(vals.size),
            'mean_iou': float(np.mean(vals)) if vals.size else float('nan'),
            'median_iou': float(np.median(vals)) if vals.size else float('nan'),
            'p10_iou': float(np.quantile(vals, 0.10)) if vals.size else float('nan'),
            'p90_iou': float(np.quantile(vals, 0.90)) if vals.size else float('nan'),
        }
        save_kv_table(summary, tables_dir / f'{args.split}_segmentation_iou_summary.csv')

        plot_error_hist(
            vals,
            out_png=figures_dir / 'fig_seg_iou_hist.png',
            title='Segmentation IoU distribution',
            xlabel='IoU',
        )
    except Exception as exc:
        print(f'NOTE: Segmentation IoU distribution skipped: {exc}')

    print('Paper-style outputs written under:', exp_dir)


if __name__ == '__main__':
    main()
