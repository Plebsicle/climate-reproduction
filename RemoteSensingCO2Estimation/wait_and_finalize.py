import argparse
import subprocess
import sys
import time
from pathlib import Path


def read_last_epoch(trace_csv: Path):
    if not trace_csv.exists():
        return None
    try:
        lines = trace_csv.read_text(encoding='utf-8').splitlines()
    except Exception:
        return None

    if len(lines) < 2:
        return None

    # Walk backward to find the last well-formed row.
    for raw in reversed(lines):
        row = raw.strip()
        if not row or row.lower().startswith('epoch'):
            continue
        parts = row.split(',')
        if not parts:
            continue
        try:
            return int(parts[0])
        except ValueError:
            continue

    return None


def torch_load_checkpoint(path: Path):
    import torch

    try:
        return torch.load(str(path), map_location='cpu')
    except Exception as exc:
        msg = str(exc)
        if 'Weights only load failed' in msg or 'weights_only' in msg:
            try:
                return torch.load(str(path), map_location='cpu', weights_only=False)
            except TypeError:
                return torch.load(str(path), map_location='cpu')
        raise


def read_checkpoint_epoch(checkpoint_path: Path):
    if not checkpoint_path.exists():
        return None
    try:
        obj = torch_load_checkpoint(checkpoint_path)
    except Exception:
        return None

    if isinstance(obj, dict) and 'epoch' in obj:
        try:
            return int(obj['epoch'])
        except Exception:
            return None
    return None


def wait_for_epoch(*, exp_dir: Path, target_epoch: int, poll_seconds: float):
    trace_csv = exp_dir / 'task_traces.csv'
    checkpoint_path = exp_dir / 'last.pt'

    print(f'Watching training progress in: {exp_dir}')
    print(f'Target epoch: {target_epoch}')

    while True:
        trace_epoch = read_last_epoch(trace_csv)
        if trace_epoch is None:
            print('Waiting: task_traces.csv not ready yet...')
            time.sleep(poll_seconds)
            continue

        if trace_epoch < target_epoch:
            print(f'Progress: epoch {trace_epoch}/{target_epoch} (waiting)')
            time.sleep(poll_seconds)
            continue

        # Trace says we're done; confirm checkpoint epoch too.
        ckpt_epoch = read_checkpoint_epoch(checkpoint_path)
        if ckpt_epoch is not None and ckpt_epoch >= target_epoch:
            print(f'Training complete: trace epoch={trace_epoch}, checkpoint epoch={ckpt_epoch}')
            return

        print(f'Trace reached {trace_epoch} but checkpoint not ready yet (ckpt_epoch={ckpt_epoch}); retrying...')
        time.sleep(poll_seconds)


def run_cmd(cmd):
    print('Running:', ' '.join(str(c) for c in cmd))
    subprocess.check_call([str(c) for c in cmd])


def main():
    parser = argparse.ArgumentParser(description='Wait for training to finish, then run eval + paper outputs once.')
    parser.add_argument('--exp-dir', type=str, required=True, help='Experiment directory containing last.pt and task_traces.csv.')
    parser.add_argument('--target-epoch', type=int, default=50, help='Epoch number to wait for in last.pt/task_traces.csv.')
    parser.add_argument('--poll-seconds', type=float, default=30.0, help='Polling interval while waiting.')

    parser.add_argument('--datadir', type=str, default='climate-data/images', help='Images root (contains training/validation).')
    parser.add_argument('--seglabeldir', type=str, default='climate-data/segmentation_labels', help='Segmentation labels root (contains training/validation).')
    parser.add_argument('--reg-file', type=str, default='climate-data/labels.csv', help='labels.csv path.')
    parser.add_argument('--split', type=str, default='validation', help="Split name under roots (default: 'validation').")
    parser.add_argument('--num-workers', type=int, default=0, help='Dataloader workers for eval (0 recommended on Windows).')

    args = parser.parse_args()

    exp_dir = Path(args.exp_dir).resolve()
    # Allow starting this before training creates the directory.
    exp_dir.mkdir(parents=True, exist_ok=True)

    wait_for_epoch(exp_dir=exp_dir, target_epoch=int(args.target_epoch), poll_seconds=float(args.poll_seconds))

    checkpoint_path = exp_dir / 'last.pt'
    eval_dir = exp_dir / 'eval'
    eval_dir.mkdir(parents=True, exist_ok=True)

    predictions_csv = eval_dir / f'{args.split}_predictions.csv'
    metrics_json = eval_dir / f'{args.split}_metrics.json'

    # 1) Final evaluation on on-disk split
    if predictions_csv.exists() and metrics_json.exists():
        print('Eval outputs already exist; skipping eval:', predictions_csv, metrics_json)
    else:
        run_cmd(
            [
                sys.executable,
                '-m',
                'RemoteSensingCO2Estimation.eval_multitask',
                '--checkpoint-path',
                str(checkpoint_path),
                '--datadir',
                str(Path(args.datadir).resolve()),
                '--seglabeldir',
                str(Path(args.seglabeldir).resolve()),
                '--reg-file',
                str(Path(args.reg_file).resolve()),
                '--split',
                str(args.split),
                '--num-workers',
                str(int(args.num_workers)),
                '--export-predictions-csv',
                str(predictions_csv),
                '--export-metrics-json',
                str(metrics_json),
            ]
        )

    # 2) Generate paper-style figures/tables from the eval outputs + checkpoint
    run_cmd(
        [
            sys.executable,
            '-m',
            'RemoteSensingCO2Estimation.make_paper_outputs',
            '--exp-dir',
            str(exp_dir),
            '--datadir',
            str(Path(args.datadir).resolve()),
            '--seglabeldir',
            str(Path(args.seglabeldir).resolve()),
            '--reg-file',
            str(Path(args.reg_file).resolve()),
            '--split',
            str(args.split),
        ]
    )

    print('Done. Outputs:')
    print(' -', metrics_json)
    print(' -', predictions_csv)
    print(' -', exp_dir / 'paper_figures')
    print(' -', exp_dir / 'paper_tables')


if __name__ == '__main__':
    main()
