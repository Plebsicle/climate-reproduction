import argparse
import re
from pathlib import Path

import torch


def torch_load_checkpoint(path: Path):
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


def is_state_dict_finite(state_dict: dict) -> bool:
    for _, tensor in state_dict.items():
        if torch.is_tensor(tensor) and not torch.isfinite(tensor).all().item():
            return False
    return True


def extract_epoch(path: Path) -> int:
    m = re.search(r'_(\d+)\.[^.]+$', path.name)
    if not m:
        return -1
    return int(m.group(1))


def main():
    parser = argparse.ArgumentParser(description='Find latest checkpoint with finite (non-NaN/Inf) weights.')
    parser.add_argument('--dir', type=str, required=True, help='Directory containing .model files.')
    args = parser.parse_args()

    ckpt_dir = Path(args.dir).resolve()
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f'Not a directory: {ckpt_dir}')

    models = sorted(ckpt_dir.glob('*.model'), key=extract_epoch, reverse=True)
    if not models:
        raise FileNotFoundError(f'No *.model files in {ckpt_dir}')

    for path in models:
        obj = torch_load_checkpoint(path)
        if not isinstance(obj, dict):
            continue
        if is_state_dict_finite(obj):
            print(str(path))
            return 0

    print('NO_FINITE_CHECKPOINT_FOUND')
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
