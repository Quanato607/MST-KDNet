#!/usr/bin/env python3
# encoding: utf-8
# Code modified from https://github.com/Wangyixinxin/ACN
import glob
import os
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader
import random

class _VolumeDataset(Dataset):
    def aug_sample(self, volumes, mask):
        """
            Args:
                volumes: list of array, [h, w, d]
                mask: array [h, w, d], segmentation volume
            Ret: x, y: [channel, h, w, d]

        """
        x = np.stack(volumes, axis=0)       # [N, H, W, D]
        y = np.expand_dims(mask, axis=0)    # [channel, h, w, d]

        if self.train:
            # crop volume
            x, y = self.random_crop(x, y)
            if random.random() < 0.5:
                x = np.flip(x, axis=1)
                y = np.flip(y, axis=1)
            if random.random() < 0.5:
                x = np.flip(x, axis=2)
                y = np.flip(y, axis=2)
            if random.random() < 0.5:
                x = np.flip(x, axis=3)
                y = np.flip(y, axis=3)
        else:
            x, y = self.center_crop(x, y)

        return x, y

    def random_crop(self, x, y):
        """
        Args:
            x: 4d array, [channel, h, w, d]
        """
        crop_size = self.crop_size
        height, width, depth = x.shape[-3:]
        sx = random.randint(0, height - crop_size[0])
        sy = random.randint(0, width - crop_size[1])
        sz = random.randint(0, depth - crop_size[2])
        crop_volume = x[:, sx:sx + crop_size[0], sy:sy + crop_size[1], sz:sz + crop_size[2]]
        crop_seg = y[:, sx:sx + crop_size[0], sy:sy + crop_size[1], sz:sz + crop_size[2]]

        return crop_volume, crop_seg

    def center_crop(self, x, y):
        crop_size = self.crop_size
        height, width, depth = x.shape[-3:]
        sx = (height - crop_size[0]) // 2
        sy = (width - crop_size[1]) // 2
        sz = (depth - crop_size[2]) // 2
        crop_volume = x[:, sx:sx + crop_size[0], sy:sy + crop_size[1], sz:sz + crop_size[2]]
        crop_seg = y[:, sx:sx + crop_size[0], sy:sy + crop_size[1], sz:sz + crop_size[2]]

        return crop_volume, crop_seg

    def normlize(self, x):
        span = x.max() - x.min()
        return (x - x.min()) / span if span else np.zeros_like(x)


    def normlize_brain(self, x, epsilon=1e-8):
        average        = x[np.nonzero(x)].mean()
        std            = x[np.nonzero(x)].std() + epsilon
        mask           = x>0
        sub_mean       = np.where(mask, x-average, x)
        x_normalized   = np.where(mask, sub_mean/std, x)
        return x_normalized

def split_dataset(data_root, test_p):
    patients_dir = glob.glob(os.path.join(data_root, "*GG", "Brats18*"))
    patients_dir.sort()
    N = int(len(patients_dir)*test_p)
    train_patients_list =  patients_dir[N:]
    val_patients_list   =  patients_dir[:N]

    return train_patients_list, val_patients_list


class Brats2018(_VolumeDataset):

    def __init__(self, patients_dir, crop_size, modes, train=True, normalization = True, dataset='brats'):
        self.patients_dir = patients_dir
        self.modes = modes
        self.train = train
        self.crop_size = crop_size
        self.normalization = normalization
        self.dataset = dataset

    def __len__(self):
        return len(self.patients_dir)

    def __getitem__(self, index):
        patient_dir = self.patients_dir[index]
        volumes = []
        modes = list(self.modes) + ['seg']
        p = "-" if self.dataset == 'brats' else '_'
        for mode in modes:
            patient_id = os.path.split(patient_dir)[-1]
            volume_path = os.path.join(patient_dir, patient_id + p + mode + '.nii.gz')
            volume = nib.load(volume_path).get_fdata()
            if not mode == "seg" and self.normalization:
                volume = self.normlize(volume)  # [0, 1.0]
            volumes.append(volume)                  # [h, w, d]
        seg_volume = volumes[-1]
        volumes = volumes[:-1]
        volume, seg_volume = self.aug_sample(volumes, seg_volume)
        # ed_volume = (seg_volume == 2) # peritumoral edema ED
        # net_volume = (seg_volume == 1) # enhancing tumor core NET
        # et_volume = (seg_volume == 4) # enhancing tumor ET
        # bg_volume = (seg_volume == 0)
        
        # seg_volume = [ed_volume, net_volume, et_volume, bg_volume]
        # seg_volume = np.concatenate(seg_volume, axis=0).astype("float32")

        # return (torch.tensor(volume.copy(), dtype=torch.float),
        #         torch.tensor(seg_volume.copy(), dtype=torch.float))
        if self.dataset == 'fets':
            wt_volume = ((seg_volume ==1)|(seg_volume==2)|(seg_volume==4)).astype('uint8')# peritumoral edema ED
            tc_volume = ((seg_volume == 1)|(seg_volume==4)).astype('uint8') # enhancing tumor core NET
            et_volume = ((seg_volume == 4)).astype('uint8') # enhancing tumor ET
            bg_volume = (seg_volume == 0).astype('uint8')
        elif self.dataset == 'brats':
            wt_volume = ((seg_volume ==1)|(seg_volume==2)|(seg_volume==3)).astype('uint8')# peritumoral edema ED
            tc_volume = ((seg_volume == 1)|(seg_volume==3)).astype('uint8') # enhancing tumor core NET
            et_volume = (seg_volume == 3).astype('uint8')
            bg_volume = np.isin(seg_volume, [0, 4]).astype('uint8')
        
        seg_volume = [wt_volume, tc_volume, et_volume, bg_volume]
        seg_volume = np.concatenate(seg_volume, axis=0).astype("float32")

        return (torch.tensor(volume.copy(), dtype=torch.float),
                torch.tensor(seg_volume.copy(), dtype=torch.float))

class Brats2018_divide(_VolumeDataset):

    def __init__(self, patients_dir, crop_size, modes, train=True, normalization = True, dataset='brats'):
        self.patients_dir = patients_dir
        self.modes = modes
        self.train = train
        self.crop_size = crop_size
        self.normalization = normalization
        self.dataset = dataset

    def __len__(self):
        return len(self.patients_dir)

    def __getitem__(self, index):
        patient_dir = self.patients_dir[index]
        volumes = []
        modes = list(self.modes) + ['seg']
        p = "-" if self.dataset == 'brats' else '_'
        for mode in modes:
            patient_id = os.path.split(patient_dir)[-1]
            volume_path = os.path.join(patient_dir, patient_id + p + mode + '.nii.gz')
            volume = nib.load(volume_path).get_fdata()
            if not mode == "seg" and self.normalization:
                volume = self.normlize(volume)  # [0, 1.0]
            volumes.append(volume)                  # [h, w, d]
        seg_volume = volumes[-1]
        volumes = volumes[:-1]
        volume, seg_volume = self.aug_sample(volumes, seg_volume)
        # ed_volume = (seg_volume == 2) # peritumoral edema ED
        # net_volume = (seg_volume == 1) # enhancing tumor core NET
        # et_volume = (seg_volume == 4) # enhancing tumor ET
        # bg_volume = (seg_volume == 0)
        
        # seg_volume = [ed_volume, net_volume, et_volume, bg_volume]
        # seg_volume = np.concatenate(seg_volume, axis=0).astype("float32")

        # return (torch.tensor(volume.copy(), dtype=torch.float),
        #         torch.tensor(seg_volume.copy(), dtype=torch.float))
        if self.dataset == 'fets':
            net_volume = ((seg_volume ==1)).astype('uint8')# peritumoral edema ED
            snfh_volume = ((seg_volume == 2)).astype('uint8') # enhancing tumor core NET
            et_volume = ((seg_volume == 4)).astype('uint8') # enhancing tumor ET
            bg_volume = (seg_volume == 0).astype('uint8')
        elif self.dataset == 'brats':
            net_volume = ((seg_volume ==1)).astype('uint8')# peritumoral edema ED
            snfh_volume = ((seg_volume == 2)).astype('uint8') # enhancing tumor core NET
            et_volume = (seg_volume == 3).astype('uint8')
            bg_volume = np.isin(seg_volume, [0, 4]).astype('uint8')
        
        seg_volume = [net_volume, snfh_volume, et_volume, bg_volume]
        seg_volume = np.concatenate(seg_volume, axis=0).astype("float32")

        return (torch.tensor(volume.copy(), dtype=torch.float),
                torch.tensor(seg_volume.copy(), dtype=torch.float))


def make_loader(config, split, *, divide=True):
    """Build only the requested split, with one case per evaluation batch."""
    if split not in {'train', 'val', 'test'}:
        raise ValueError(split)
    dataset = config['dataset']
    expected = {'brats': ['t2f', 't1n', 't1c', 't2w'],
                'fets': ['flair', 't1', 't1ce', 't2']}[dataset]
    if config['modalities'] != expected:
        raise ValueError(f"Input channels must be ordered as {expected}")
    prefix = {'fets': 'FeTS', 'brats': 'BraTS'}[dataset]
    root = config['path_to_data']
    seen = set()
    splits = {}
    for key in ('train', 'val', 'test'):
        paths = sorted(p for p in glob.glob(os.path.join(root, key, prefix + '*'))
                       if os.path.isdir(p))
        ids = {os.path.basename(p) for p in paths}
        if seen & ids:
            raise ValueError("Subject IDs overlap across train, val or test")
        seen.update(ids)
        splits[key] = paths
    if not splits[split]:
        raise ValueError(f"No subjects in {root}/{split}")
    training = split == 'train'
    cls = Brats2018_divide if divide else Brats2018
    cases = cls(splits[split], tuple(config['inputshape']), expected,
                train=training, dataset=dataset)
    return DataLoader(cases, batch_size=int(config['batch_size_tr']) if training else 1,
                      num_workers=int(config.get('workers', 4)), pin_memory=torch.cuda.is_available(),
                      shuffle=training)


def make_data_loaders(config):
    return {'train': make_loader(config, 'train', divide=False),
            'eval': make_loader(config, 'val', divide=False)}


def make_data_loaders_divide(config):
    return {'train': make_loader(config, 'train'), 'eval': make_loader(config, 'val')}
