"""Spine-polyline auxiliary supervision (Improvement B).

Every MAGFiLO annotation carries a ``spine`` polyline (the filament's central
axis) that the baseline pipeline ignores. Predicting a rasterized spine mask
as a second output channel teaches the network filament *connectivity*: a
filament whose body is broken by bright threads still has one continuous
spine, so the auxiliary task pushes the features toward contiguous instances
— directly attacking the fragmentation (one-to-many) penalty.

Components
----------
* :func:`spines_to_mask` -- rasterize spine polylines into a binary mask.
* :class:`SpineAuxCropDataset` / :class:`SpineAuxValDataset` -- return a
  2-channel target ``(filament, spine)``. Augmentation reuses the existing
  ``src.dataset`` registry by bit-packing both masks into one uint8 plane.
* :class:`SpineAuxLoss` -- base loss on channel 0 + weighted Dice on channel 1.

Training a spine model sets ``model.out_channels = 2``; at inference only
channel 0 (the filament probability) is used — ``improvement.ensemble``
slices it automatically.

How to run
----------
Not executed directly; enabled in ``improvement.train_improved`` via
``--spine --spine-weight 0.3``.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

from src.dataset import (
    IMG_SIZE,
    FilamentCropDataset,
    FilamentValDataset,
    anns_to_mask,
    normalize,
    read_gray,
)

SPINE_THICKNESS = 5  # px; ~ median filament width so the target is learnable


def spines_to_mask(anns, h=IMG_SIZE, w=IMG_SIZE, thickness=SPINE_THICKNESS):
    """Rasterize the spine polylines of a list of annotations into one mask."""
    mask = np.zeros((h, w), dtype=np.uint8)
    for ann in anns:
        spine = ann.get("spine") or []
        pts = np.asarray(spine, dtype=np.float64).reshape(-1, 2)
        if len(pts) < 2:
            continue
        cv2.polylines(mask, [np.round(pts).astype(np.int32)],
                      isClosed=False, color=1, thickness=thickness)
    return mask


def _pack(mask, spine):
    """Pack (filament, spine) binary masks into one uint8 plane (values 0-3).

    Lets the single-mask augmentation registry from ``src.dataset`` transform
    both targets in lockstep (all registered mask ops are value-preserving:
    flips, rot90, nearest-neighbor remap).
    """
    return (mask & 1) | ((spine & 1) << 1)


def _unpack(packed):
    return packed & 1, (packed >> 1) & 1


class SpineAuxCropDataset(FilamentCropDataset):
    """Filament-biased crops with a 2-channel (filament, spine) target."""

    def __init__(self, *args, spine_thickness=SPINE_THICKNESS, preprocess_fn=None, **kw):
        super().__init__(*args, **kw)
        self.spine_thickness = spine_thickness
        self.preprocess_fn = preprocess_fn

    def _load(self, idx):
        if idx in self._cache:
            return self._cache[idx]
        s = self.samples[idx]
        img = read_gray(self.image_dir / s["file_name"])
        if self.preprocess_fn is not None:
            img = self.preprocess_fn(img)
        mask = anns_to_mask(s["anns"])
        spine = spines_to_mask(s["anns"], thickness=self.spine_thickness)
        packed = _pack(mask, spine)
        if len(self._cache) > 24:
            self._cache.pop(next(iter(self._cache)))
        self._cache[idx] = (img, packed)
        return img, packed

    def __getitem__(self, _):
        rng = np.random
        s_idx = rng.randint(len(self.samples))
        img, packed = self._load(s_idx)
        c = self.crop
        anns = self.samples[s_idx]["anns"]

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
        packed_c = packed[y0:y0 + c, x0:x0 + c].copy()

        if self.augment_fn is not None:
            img_c, packed_c = self.augment_fn(img_c, packed_c)

        mask_c, spine_c = _unpack(packed_c)
        x = torch.from_numpy(normalize(img_c))[None]
        y = torch.from_numpy(
            np.stack([mask_c, spine_c]).astype(np.float32))  # (2, H, W)
        return x, y


class SpineAuxValDataset(FilamentValDataset):
    """Deterministic validation tiles with the 2-channel target."""

    def __init__(self, *args, spine_thickness=SPINE_THICKNESS, preprocess_fn=None, **kw):
        super().__init__(*args, **kw)
        self.spine_thickness = spine_thickness
        self.preprocess_fn = preprocess_fn

    def __getitem__(self, i):
        s, x0, y0 = self.index[i]
        img = read_gray(self.image_dir / s["file_name"])
        if self.preprocess_fn is not None:
            img = self.preprocess_fn(img)
        mask = anns_to_mask(s["anns"])
        spine = spines_to_mask(s["anns"], thickness=self.spine_thickness)
        c = self.crop
        x = torch.from_numpy(normalize(img[y0:y0 + c, x0:x0 + c]))[None]
        y = torch.from_numpy(np.stack([
            mask[y0:y0 + c, x0:x0 + c],
            spine[y0:y0 + c, x0:x0 + c],
        ]).astype(np.float32))
        return x, y


class SpineAuxLoss(nn.Module):
    """Composite loss over a 2-channel prediction.

    ``base_loss`` (the configured Dice/Focal/Tversky mix) is applied to the
    filament channel; a plain Dice term weighted by ``spine_weight`` is
    applied to the spine channel.
    """

    def __init__(self, base_loss, spine_weight=0.3):
        super().__init__()
        self.base = base_loss
        self.spine = smp.losses.DiceLoss(mode="binary")
        self.spine_weight = spine_weight

    def forward(self, logits, target):
        # .contiguous(): channel slices are strided views, and the focal loss
        # inside the base criterion flattens with .view(-1).
        main = self.base(logits[:, :1].contiguous(), target[:, :1].contiguous())
        aux = self.spine(logits[:, 1:2].contiguous(), target[:, 1:2].contiguous())
        return main + self.spine_weight * aux
