import os
import json
import numpy as np
import rasterio as rio
import torch
from rasterio.features import rasterize
from shapely.geometry import Polygon
from torchvision import transforms
import cv2

from RemoteSensingCO2Estimation.custom_augmentations import Flip, Mirror, Rotate
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate


def normalize_filename_key(filename, target_ext=None):
    """Normalize dataset file names across JSON URLs, CSV rows, and disk files."""
    base = os.path.basename(str(filename))
    if target_ext and base.lower().endswith('.png'):
        base = os.path.splitext(base)[0] + target_ext
    if target_ext and base.lower().endswith('.json'):
        base = os.path.splitext(base)[0] + target_ext
    if '-' in base and ('http://' in str(filename) or 'https://' in str(filename)):
        base = base.split('-', 1)[1]
    return base.replace(':', '_')


WEATHER_COLUMNS = ('temp', 'humidity', 'wind-u', 'wind-v')


def collect_image_filename_keys(image_dir):
    """Collect normalized filename keys for all GeoTIFF images under a directory."""
    keys = set()
    if image_dir is None:
        return keys
    for root, _, files in os.walk(str(image_dir)):
        for filename in files:
            if filename.lower().endswith('.tif'):
                keys.add(normalize_filename_key(filename))
    return keys


def compute_preprocessing_stats(reg_data, *, image_min=0.0, image_max=10000.0):
    """Compute min/max stats needed for the paper preprocessing.

    - Weather variables are min-max scaled to [0, 1].
    - gen_output is transformed via log1p and then min-max scaled to [0, 1].
    - Image scaling defaults to Sentinel-2 reflectance bounds [0, 10000].
    """
    if reg_data is None:
        raise ValueError('reg_data is required to compute preprocessing stats.')

    weather_values = reg_data.loc[:, WEATHER_COLUMNS].to_numpy(dtype=np.float32, copy=True)
    weather_min = np.nanmin(weather_values, axis=0)
    weather_max = np.nanmax(weather_values, axis=0)

    gen_values = reg_data['gen_output'].to_numpy(dtype=np.float32, copy=True)
    gen_values = gen_values[~np.isnan(gen_values)]
    if gen_values.size == 0:
        raise ValueError('No non-NaN gen_output values found in reg_data.')
    gen_log = np.log1p(gen_values)
    gen_log_min = float(np.nanmin(gen_log))
    gen_log_max = float(np.nanmax(gen_log))

    return {
        'weather_min': weather_min,
        'weather_max': weather_max,
        'gen_log_min': gen_log_min,
        'gen_log_max': gen_log_max,
        'image_min': float(image_min),
        'image_max': float(image_max),
    }


def inverse_transform_gen_output(gen_output_scaled, gen_log_min, gen_log_max):
    """Invert (min-max over log1p) scaling back to MW units."""
    scale = (gen_log_max - gen_log_min)
    if torch.is_tensor(gen_output_scaled):
        gen_log = gen_output_scaled * scale + gen_log_min
        return torch.expm1(gen_log)
    gen_log = gen_output_scaled * scale + gen_log_min
    return np.expm1(gen_log)


class MultiTaskDataset(Dataset):
    """Smoke plumes subset dataset."""
    def __init__(self, channels, size=None, reg_data=None,
                 datadir=None, seglabeldir=None, mult=1,
                 transform=None, allowed_filename_keys=None):
        """
        Args:
            datadir (string): Path to the folder of the images.
        """
        fuel_type_dict = {
            'Fossil Brown coal/Lignite': 0,
            'Fossil Hard coal': 1,
            'Fossil Gas': 2,
            'Fossil Peat': 3,
            'Fossil Coal-derived gas': 2,
            'Fossil Oil': 3}

        self.datadir = datadir
        self.seglabeldir = seglabeldir
        self.reg_data = reg_data.copy()
        self.transform = transform
        self.channels = np.array(channels)
        self.allowed_filename_keys = None if allowed_filename_keys is None else set(allowed_filename_keys)
        self.reg_data['filename_key'] = self.reg_data['filename'].apply(
            lambda name: normalize_filename_key(name))

        self.size = size
        if self.size is None:
            raise ValueError('`size` must be provided to build segmentation masks.')
        if not os.path.isdir(self.datadir):
            raise FileNotFoundError('Image directory not found: {}'.format(self.datadir))
        if not os.path.isdir(self.seglabeldir):
            raise FileNotFoundError('Segmentation label directory not found: {}'.format(self.seglabeldir))

        # list of image files, labels (positive or negative), segmentation
        # label vector edge coordinates
        self.imgfiles = []
        self.labels = []
        self.weather = []
        self.gen_outputs = []
        self.seglabels = []
        self.fossil_type = []

        # list of indices of positive and negative images
        self.positive_indices = []
        self.negative_indices = []

        # read in segmentation label files
        seglabels = []
        segfile_lookup = {}

        for seglabelfile in sorted(os.listdir(self.seglabeldir)):
            if not seglabelfile.lower().endswith('.json'):
                continue
            with open(os.path.join(self.seglabeldir, seglabelfile), 'r',
                      encoding='utf-8') as handle:
                segdata = json.load(handle)
            seglabels.append(segdata)
            segfile_lookup[normalize_filename_key(
                segdata['data']['image'], target_ext='.tif')] = len(seglabels) - 1

        # read in image file names for positive images
        idx = 0
        for root, _, files in os.walk(self.datadir):
            for filename in files:
                if not filename.endswith('.tif'):
                    continue
                filename_key = normalize_filename_key(filename)
                if self.allowed_filename_keys is not None and filename_key not in self.allowed_filename_keys:
                    continue
                if filename_key not in segfile_lookup.keys():
                    continue
                matching_rows = self.reg_data[self.reg_data['filename_key'] == filename_key]
                polygons = []
                for completions in seglabels[segfile_lookup[filename_key]]['completions']:
                    for result in completions['result']:
                        polygons.append(
                            np.array(
                                result['value']['points'] + [result['value']['points'][0]]) * self.size / 100)
                        # factor necessary to scale edge coordinates
                        # appropriately
                if 'positive' in root and polygons != []:
                    if len(matching_rows) != 0 and sum(matching_rows['gen_output'].isna()) == 0:
                        self.positive_indices.append(idx)
                        self.labels.append(True)
                        self.imgfiles.append(os.path.join(root, filename))
                        self.seglabels.append(polygons)
                        self.fossil_type.append(fuel_type_dict[matching_rows['fuel_type'].unique()[0]])
                        self.gen_outputs.append(matching_rows['gen_output'].values[0])
                        self.weather.append(matching_rows[
                            ['temp', 'humidity', 'wind-u', 'wind-v']].to_numpy())
                        idx += 1
        # add as many negative example images
        for root, _, files in os.walk(self.datadir):
            for filename in files:
                if not filename.endswith('.tif'):
                    continue
                if idx >= len(self.positive_indices) * 2:
                    break
                if 'negative' in root:
                    filename_key = normalize_filename_key(filename)
                    if self.allowed_filename_keys is not None and filename_key not in self.allowed_filename_keys:
                        continue
                    matching_rows = self.reg_data[self.reg_data['filename_key'] == filename_key]
                    if len(matching_rows) != 0 and sum(matching_rows['gen_output'].isna()) == 0:
                        self.negative_indices.append(idx)
                        self.labels.append(False)
                        self.imgfiles.append(os.path.join(root, filename))
                        self.seglabels.append([])
                        self.gen_outputs.append(matching_rows['gen_output'].values[0])
                        self.fossil_type.append(fuel_type_dict[matching_rows['fuel_type'].unique()[0]])
                        self.weather.append(matching_rows[
                                                         ['temp', 'humidity', 'wind-u', 'wind-v']].to_numpy())
                        idx += 1
        # turn lists into arrays
        self.imgfiles = np.array(self.imgfiles)
        self.gen_outputs = np.array(self.gen_outputs)
        self.labels = np.array(self.labels)
        self.fossil_type = np.array(self.fossil_type)
        self.weather = np.array(self.weather)
        self.positive_indices = np.array(self.positive_indices)
        self.negative_indices = np.array(self.negative_indices)
        if mult > 1:
            self.imgfiles = np.array([*self.imgfiles] * mult)
            self.labels = np.array([*self.labels] * mult)
            self.weather = np.array([*self.weather] * mult)
            self.gen_outputs = np.array([*self.gen_outputs] * mult)
            self.positive_indices = np.array([*self.positive_indices] * mult)
            self.negative_indices = np.array([*self.negative_indices] * mult)
            self.seglabels = self.seglabels * mult
            self.fossil_type = np.array([*self.fossil_type] * mult)

    def __len__(self):
        """Returns length of data set."""
        return len(self.imgfiles)

    def __getitem__(self, idx):
        """Read in image data, preprocess, build segmentation mask, and apply
        transformations."""

        imgfile = rio.open(self.imgfiles[idx])
        imgdata = np.array([imgfile.read(i) for i in
                            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13]])
        # keep only selected channels
        imgdata = imgdata[self.channels]

        size = imgdata.shape[1]
        # force image shape to be square
        if imgdata.shape[1] != size:
            newimgdata = np.empty((len(self.channels), size, imgdata.shape[2]))
            newimgdata[:, :imgdata.shape[1], :] = imgdata[:,
                                                          :imgdata.shape[1], :]
            newimgdata[:, imgdata.shape[1]:, :] = imgdata[:,
                                                          imgdata.shape[1] - 1:, :]
            imgdata = newimgdata
        if imgdata.shape[2] != size:
            newimgdata = np.empty((len(self.channels), size, size))
            newimgdata[:, :, :imgdata.shape[2]] = imgdata[:,
                                                          :, :imgdata.shape[2]]
            newimgdata[:, :, imgdata.shape[2]:] = imgdata[:,
                                                          :, imgdata.shape[2] - 1:]
            imgdata = newimgdata

        # rasterize segmentation polygons
        fptdata = np.zeros(imgdata.shape[1:], dtype=np.uint8)
        polygons = self.seglabels[idx].copy()
        shapes = []

        if len(polygons) > 0:
            for pol in polygons:
                try:
                    pol = Polygon(pol)
                    shapes.append(pol)
                except ValueError:
                    continue
            fptdata = rasterize(((g, 1) for g in shapes),
                                out_shape=fptdata.shape,
                                all_touched=True,
                                fill=0,
                                default_value=1,
                                dtype=np.uint8)
        list_polygons = [pol.tolist() for pol in polygons]

        if size == 300:
            fptcropped = fptdata[int((fptdata.shape[0] - 120) / 2):int((fptdata.shape[0] + 120) / 2),
                                 int((fptdata.shape[1] - 120) / 2):int((fptdata.shape[1] + 120) / 2)]
            if np.sum(fptcropped) == np.sum(fptdata):
                fptdata = fptcropped
                imgdata = imgdata[:, int((imgdata.shape[1] - 120) / 2):int((imgdata.shape[1] + 120) / 2),
                                  int((imgdata.shape[2] - 120) / 2):int((imgdata.shape[2] + 120) / 2)]
            else:
                imgdata = cv2.resize(np.transpose(imgdata, (1, 2, 0)).astype('float32'), (120, 120),
                                     interpolation=cv2.INTER_CUBIC)
                imgdata = np.transpose(imgdata, (2, 0, 1))
                fptdata = cv2.resize(fptdata.astype(np.uint8), (120, 120),
                                     interpolation=cv2.INTER_NEAREST)

        sample = {
            'idx': idx,
            'lbl': self.labels[idx],
            'img': imgdata,
            'fpt': fptdata,
            'type': self.fossil_type[idx],
            'gen_output': self.gen_outputs[idx],
            'gen_output_raw': self.gen_outputs[idx],
            'weather': self.weather[idx],
            'polygons': list_polygons,
            'imgfile': self.imgfiles[idx]
        }

        # apply transformations
        if self.transform:
            sample = self.transform(sample)

        return sample


class ToTensor(object):
    """Convert ndarrays in sample to Tensors."""
    def __call__(self, sample):
        """
        :param sample: sample to be converted to Tensor
        :return: converted Tensor sample
        """

        out = dict(sample)
        out['img'] = torch.from_numpy(sample['img'].copy())
        out['fpt'] = torch.from_numpy(sample['fpt'].copy())
        return out


class Randomize(object):
    """Randomize image orientation including rotations by integer multiples of
       90 deg, (horizontal) mirroring, and (vertical) flipping."""

    def __call__(self, sample):
        """
        :param sample: sample to be randomized
        :return: randomized sample
        """
        imgdata = sample['img']
        fptdata = sample['fpt']

        # mirror horizontally
        func = Mirror()
        imgdata, fptdata = func(imgdata, fptdata)
        # flip vertically
        func = Flip()
        imgdata, fptdata = func(imgdata, fptdata)
        # rotate by [0,1,2,3]*90 deg
        func = Rotate()
        imgdata, fptdata = func(imgdata, fptdata)

        out = dict(sample)
        out['img'] = imgdata.copy()
        out['fpt'] = fptdata.copy()
        return out


class ZScoreNormalize(object):
    """Z-score normalize pixel values using precomputed per-channel mean/std.

    This is the original preprocessing used by the baseline code.
    The paper's physics-guided setup instead uses min-max scaling to [0, 1].
    """
    def __init__(self, channels):
        self.channels_means = np.array(
            [960.97437, 1110.9012, 1250.0942, 1259.5178, 1500.98,
             1989.6344, 2155.846, 2251.6265, 2272.9438, 2442.6206,
             1914.3, 1512.0585])
        self.channels_stds = np.array(
            [1302.0157, 1418.4988, 1381.5366, 1406.7112, 1387.4155, 1438.8479,
             1497.8815, 1604.1998, 1516.532, 1827.3025, 1303.83, 1189.9052])

        self.channel_means = self.channels_means[channels]
        self.channel_stds = self.channels_stds[channels]


    def __call__(self, sample):
        """
        :param sample: sample to be normalized
        :return: normalized sample
        """
        sample['img'] = (sample['img'] - self.channel_means.reshape(
            sample['img'].shape[0], 1, 1)) / self.channel_stds.reshape(
            sample['img'].shape[0], 1, 1)
        return sample


class PaperPreprocess(object):
    """Paper preprocessing.

    - Scale image channels to [0, 1] using fixed reflectance bounds.
    - Min-max scale weather variables to [0, 1].
    - Transform gen_output using log1p, then min-max scale to [0, 1].
    """

    def __init__(self, preprocessing_stats):
        self.stats = dict(preprocessing_stats)
        self.weather_min = np.asarray(self.stats['weather_min'], dtype=np.float32)
        self.weather_max = np.asarray(self.stats['weather_max'], dtype=np.float32)
        self.gen_log_min = float(self.stats['gen_log_min'])
        self.gen_log_max = float(self.stats['gen_log_max'])
        self.image_min = float(self.stats.get('image_min', 0.0))
        self.image_max = float(self.stats.get('image_max', 10000.0))

    def __call__(self, sample):
        eps = 1e-12

        # image min-max to [0, 1]
        img = sample['img'].astype(np.float32, copy=False)
        denom_img = max(self.image_max - self.image_min, eps)
        img = (img - self.image_min) / denom_img
        sample['img'] = np.clip(img, 0.0, 1.0)

        # weather min-max to [0, 1]
        weather = np.asarray(sample['weather'], dtype=np.float32)
        denom_w = np.maximum(self.weather_max - self.weather_min, eps)
        sample['weather'] = (weather - self.weather_min) / denom_w

        # gen_output: preserve raw + transform (log1p + minmax)
        if 'gen_output_raw' not in sample:
            sample['gen_output_raw'] = sample['gen_output']
        gen_raw = float(sample['gen_output_raw'])
        gen_log = np.log1p(gen_raw)
        denom_g = max(self.gen_log_max - self.gen_log_min, eps)
        sample['gen_output'] = (gen_log - self.gen_log_min) / denom_g

        return sample


# Backwards-compat alias
Normalize = ZScoreNormalize


def create_dataset(*args, apply_transforms=True, train=False, size=120,
                   channels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
                   preprocessing='paper', preprocessing_stats=None,
                   allowed_filename_keys=None,
                   **kwargs):
    """Create a dataset; uses same input parameters as PowerPlantDataset.
    :param apply_transforms: if `True`, apply available transformations
    :return: data set"""
    data_transforms = None
    if apply_transforms:
        preprocess_ops = []
        if preprocessing == 'paper':
            if preprocessing_stats is None:
                preprocessing_stats = compute_preprocessing_stats(kwargs.get('reg_data'))
            preprocess_ops.append(PaperPreprocess(preprocessing_stats))
        elif preprocessing == 'zscore':
            preprocess_ops.append(ZScoreNormalize(np.array(channels)))
        else:
            raise ValueError("Unknown preprocessing '{}'. Use 'paper' or 'zscore'.".format(preprocessing))

        if train:
            data_transforms = transforms.Compose([
                *preprocess_ops,
                Randomize(),
                ToTensor()])
        else:
            data_transforms = transforms.Compose([
                *preprocess_ops,
                ToTensor()])

    data = MultiTaskDataset(
        channels=channels,
        size=size,
        *args,
        **kwargs,
        transform=data_transforms,
        allowed_filename_keys=allowed_filename_keys,
    )
    return data


def multitask_collate_fn(batch):
    """Batch tensors normally but keep variable-length metadata as Python lists."""
    collated = {}
    variable_length_keys = {'polygons', 'imgfile'}

    for key in batch[0]:
        values = [sample[key] for sample in batch]
        if key in variable_length_keys:
            collated[key] = values
        else:
            collated[key] = default_collate(values)

    return collated
