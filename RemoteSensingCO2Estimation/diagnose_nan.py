import os
import sys
import numpy as np
import pandas as pd


def main():
    # Local imports so this script can run from repo root.
    from RemoteSensingCO2Estimation.dataset_multitask import create_dataset, compute_preprocessing_stats

    labels_csv = os.environ.get('LABELS_CSV', 'climate-data/labels.csv')
    images_dir = os.environ.get('IMAGES_DIR', 'climate-data/images/validation')
    seg_dir = os.environ.get('SEG_DIR', 'climate-data/segmentation_labels/validation')

    reg = pd.read_csv(labels_csv)
    reg_nonan = reg[~reg['gen_output'].isna()].copy()

    stats = compute_preprocessing_stats(reg_nonan)

    ds = create_dataset(
        datadir=str(images_dir) + os.sep,
        seglabeldir=str(seg_dir) + os.sep,
        reg_data=reg,
        mult=1,
        channels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        preprocessing='paper',
        preprocessing_stats=stats,
    )

    print('samples', len(ds))

    n_img_nan = 0
    n_weather_nan = 0
    n_gen_scaled_nan = 0
    max_check = min(100, len(ds))

    for i in range(max_check):
        s = ds[i]
        img = np.asarray(s['img'], dtype=np.float32)
        w = np.asarray(s['weather'], dtype=np.float32)
        g = float(s['gen_output'])

        if np.isnan(img).any():
            n_img_nan += 1
        if np.isnan(w).any():
            n_weather_nan += 1
        if not np.isfinite(g):
            n_gen_scaled_nan += 1

    print('checked', max_check)
    print('img_nan_samples', n_img_nan)
    print('weather_nan_samples', n_weather_nan)
    print('gen_scaled_nonfinite_samples', n_gen_scaled_nan)


if __name__ == '__main__':
    sys.exit(main())
