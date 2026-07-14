"""Multi-annotator consensus soft labels (Improvement D).

The same H-alpha observation appears in the training JSON once per annotator
batch. The baseline treats each pass as an independent sample, so the network
receives *contradictory hard labels* for identical pixels (annotator A says
filament, annotator B says background). Training instead on the **mean mask
across annotators** turns disagreement into a soft target in [0, 1]:

* pixels every annotator marked stay 1.0 (confident core),
* ambiguous boundary/barb pixels get fractional values,

which calibrates the predicted probabilities near ambiguous structures and
makes threshold selection (fixed, Otsu, or per-station) more stable.

Components
----------
* :func:`group_by_file` -- collapse per-annotator samples into one entry per
  underlying JPEG, keeping each annotator's pass separately.
* :func:`consensus_mask` -- mean of the per-pass binary masks (float32).
* :class:`SoftLabelCropDataset` -- filament-biased crops with soft targets.

Validation still uses the per-annotator :class:`src.dataset.FilamentValDataset`
so the monitored Dice stays comparable with baseline runs.

How to run
----------
Not executed directly; enabled in ``improvement.train_improved`` via
``--soft-labels``. Dice/Tversky/Focal (as implemented in ``smp``) all accept
float targets, so the configured loss works unchanged.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.dataset import IMG_SIZE, anns_to_mask, normalize, read_gray


def group_by_file(samples):
    """Collapse annotator passes into one group per underlying JPEG.

    Returns a list of dicts with keys:
        ``file_name`` -- the JPEG name,
        ``passes``    -- list of annotation lists (one per annotator),
        ``anns``      -- flat list of all annotations (for crop biasing).
    """
    by_file = {}
    for s in samples:
        by_file.setdefault(s["file_name"], []).append(s)
    groups = []
    for file_name, ss in sorted(by_file.items()):
        groups.append({
            "file_name": file_name,
            "passes": [s["anns"] for s in ss],
            "anns": [ann for s in ss for ann in s["anns"]],
        })
    return groups


def consensus_mask(passes, h=IMG_SIZE, w=IMG_SIZE):
    """Mean of per-annotator binary masks -> float32 soft mask in [0, 1]."""
    if not passes:
        return np.zeros((h, w), dtype=np.float32)
    acc = np.zeros((h, w), dtype=np.float32)
    for anns in passes:
        acc += anns_to_mask(anns, h, w)
    return acc / len(passes)


class SoftLabelCropDataset(Dataset):
    """Random filament-biased crops with consensus soft-label targets.

    Mirrors :class:`src.dataset.FilamentCropDataset` but each underlying JPEG
    is one sample whose target is the annotator-mean mask. Augmentation reuses
    the ``src.dataset`` registry by round-tripping the soft mask through uint8
    (255 levels are ample for <=6 annotators).
    """

    def __init__(self, groups, image_dir, crop=512, length=2000, pos_bias=0.85,
                 augment_fn=None, preprocess_fn=None):
        self.groups = groups
        self.image_dir = Path(image_dir)
        self.crop = crop
        self.length = length
        self.pos_bias = pos_bias
        self.augment_fn = augment_fn
        self.preprocess_fn = preprocess_fn
        self._cache = {}  # group idx -> (img_u8, soft_mask_u8); ~8.4 MB each

    def __len__(self):
        return self.length

    def _load(self, idx):
        if idx in self._cache:
            return self._cache[idx]
        g = self.groups[idx]
        img = read_gray(self.image_dir / g["file_name"])
        if self.preprocess_fn is not None:
            img = self.preprocess_fn(img)
        soft_u8 = np.round(consensus_mask(g["passes"]) * 255).astype(np.uint8)
        if len(self._cache) > 12:  # bound worker memory
            self._cache.pop(next(iter(self._cache)))
        self._cache[idx] = (img, soft_u8)
        return img, soft_u8

    def __getitem__(self, _):
        rng = np.random
        g_idx = rng.randint(len(self.groups))
        img, soft_u8 = self._load(g_idx)
        c = self.crop
        anns = self.groups[g_idx]["anns"]

        if anns and rng.rand() < self.pos_bias:
            ann = anns[rng.randint(len(anns))]
            x, y, w, h = ann["bbox"]
            cx = int(x + w / 2 + rng.randint(-c // 3, c // 3 + 1))
            cy = int(y + h / 2 + rng.randint(-c // 3, c // 3 + 1))
        else:
            cx, cy = rng.randint(IMG_SIZE), rng.randint(IMG_SIZE)

        x0 = int(np.clip(cx - c // 2, 0, IMG_SIZE - c))
        y0 = int(np.clip(cy - c // 2, 0, IMG_SIZE - c))
        img_c = img[y0:y0 + c, x0:x0 + c].copy()
        soft_c = soft_u8[y0:y0 + c, x0:x0 + c].copy()

        if self.augment_fn is not None:
            img_c, soft_c = self.augment_fn(img_c, soft_c)

        x = torch.from_numpy(normalize(img_c))[None]
        y = torch.from_numpy(soft_c.astype(np.float32) / 255.0)[None]
        return x, y
