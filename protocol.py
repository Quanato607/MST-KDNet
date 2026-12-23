"""Shared input order, preprocessing contract and read-only scoring."""
from pathlib import Path
import numpy as np
import torch
import yaml
from utils import measure_dice_score, measure_hd95


CHANNELS = ('flair', 't1', 't1ce', 't2')
# Preserve the original configuration order. Derive labels from the active channels.
MASKS = tuple(tuple(bool(code & (8 >> j)) for j in range(4))
              for code in (1, 4, 2, 8, 5, 6, 10, 3, 9, 12, 14, 11, 13, 7, 15))
NAMES = tuple('+'.join(name for name, on in zip(CHANNELS, mask) if on) for mask in MASKS)


def read_config(path):
    with open(path, encoding='utf8') as f:
        cfg = yaml.safe_load(f)
    if tuple(cfg['inputshape']) != (160, 192, 128):
        raise ValueError("The published MST-KDNet expects a 160 x 192 x 128 crop")
    return cfg, Path(cfg['path_to_log']) / (cfg['dataset'] + '_mstkdnet')


def masked(x, index):
    return x * x.new_tensor(MASKS[index]).view(1, 4, 1, 1, 1)


@torch.no_grad()
def evaluate(model, loader, device, indices=range(15)):
    """Average each region over cases. Return Dice then HD95 in WT, TC, ET order."""
    was_training = model.training
    model.eval()
    totals = {i: np.zeros(6, dtype=float) for i in indices}
    count = 0
    try:
        for images, labels in loader:
            if images.shape[0] != 1 or labels.shape[0] != 1:
                raise ValueError('Evaluation expects one case per batch')
            images = images.to(device)
            for i in totals:
                seg = model(masked(images, i))[0]
                wt, et, tc = measure_dice_score(seg, labels, divide=True)
                hw, he, hc = measure_hd95(seg, labels, divide=True)
                scores = np.array([wt, tc, et, hw, hc, he], dtype=float)
                if not np.isfinite(scores).all() or not torch.isfinite(seg).all():
                    raise ValueError('Non-finite prediction or metric')
                totals[i] += scores
            count += 1
        if not count:
            raise ValueError('No evaluation cases')
        return {NAMES[i]: values / count for i, values in totals.items()}
    finally:
        model.train(was_training)
