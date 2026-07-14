"""Dataset utilities for the Solar Filament Segmentation Challenge 2026.

The ground truth is a COCO-format JSON where each "image" entry is one
annotator's pass over one H-alpha observation (the same JPEG file may appear
under several image ids, one per annotator batch). Per the competition data
description, each annotated sample is treated as an independent training
sample.

Filaments cover ~0.1% of a 2048x2048 frame, so training uses random crops at
native resolution, biased towards crop centers that contain filaments.

Three dataset classes are provided:

1. :class:`FilamentCropDataset`
   Stage-1 training. Returns random 512x512 crops with filament-biased
   positioning and configurable augmentation.

2. :class:`FilamentValDataset`
   Validation. Returns a deterministic tiled grid of crops covering each
   annotated sample, keeping all filament-positive tiles plus a random
   sample of empty tiles for balanced loss/Dice monitoring.

3. :class:`FilamentFullFrameDataset`
   Stage-2 fine-tuning. Returns full 2048x2048 images without cropping.
   Used after crop-based training to let the model learn coherent
   full-frame predictions without tile-boundary artifacts.

Augmentation is implemented as a small registry of named transforms composed by
:func:`build_augment` from a config list. Datasets receive the resulting
callable as ``augment_fn`` rather than hardcoding the pipeline.

Registered augmentation names:
    ``flip_rot``, ``gamma``, ``contrast``, ``blur``, ``elastic``,
    ``coarse_dropout``.

How to run
----------
Not executed directly. Used by ``train.py`` (training/val/full-frame) and
``evaluate.py`` (ground-truth masks). Configure the augmentation pipeline via
``Config.augment`` (list of ``{"name": ..., **params}`` entries).
"""

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils
from scipy.ndimage import label
from torch.utils.data import Dataset

IMG_SIZE = 2048

# Grayscale normalization applied everywhere (training and inference).
NORM_MEAN = 0.396
NORM_STD = 0.174


# --- Augmentation registry -------------------------------------------------
# Each transform: fn(img_u8, mask_u8, rng, **params) -> (img_u8, mask_u8)
AUGS = {}


def _register_aug(name):
    def deco(fn):
        AUGS[name] = fn
        return fn
    return deco


@_register_aug("flip_rot")
def _aug_flip_rot(img, mask, rng, **_):
    k = rng.randint(4)
    if k:
        img, mask = np.rot90(img, k).copy(), np.rot90(mask, k).copy()
    if rng.rand() < 0.5:
        img, mask = np.fliplr(img).copy(), np.fliplr(mask).copy()
    return img, mask


@_register_aug("gamma")
def _aug_gamma(img, mask, rng, prob=0.7, range=(0.8, 1.25), **_):
    if rng.rand() < prob:
        g = rng.uniform(*range)
        lut = ((np.arange(256) / 255.0) ** g * 255).astype(np.uint8)
        img = lut[img]
    return img, mask


@_register_aug("contrast")
def _aug_contrast(img, mask, rng, prob=0.7, alpha=(0.85, 1.15), beta=(-15, 15), **_):
    if rng.rand() < prob:
        a = rng.uniform(*alpha)
        b = rng.uniform(*beta)
        img = cv2.convertScaleAbs(img, alpha=a, beta=b)
    return img, mask


@_register_aug("blur")
def _aug_blur(img, mask, rng, prob=0.3, ksize=3, sigma=(0.3, 1.0), **_):
    if rng.rand() < prob:
        k = ksize if ksize % 2 == 1 else ksize + 1
        img = cv2.GaussianBlur(img, (k, k), rng.uniform(*sigma))
    return img, mask


@_register_aug("elastic")
def _aug_elastic(img, mask, rng, prob=0.3, alpha=60, sigma=8, **_):
    if rng.rand() < prob:
        h, w = img.shape
        dx = rng.uniform(-1, 1, (h, w)).astype(np.float32) * alpha
        dy = rng.uniform(-1, 1, (h, w)).astype(np.float32) * alpha
        cv2.GaussianBlur(dx, (0, 0), sigma, dst=dx)
        cv2.GaussianBlur(dy, (0, 0), sigma, dst=dy)
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (x + dx).astype(np.float32)
        map_y = (y + dy).astype(np.float32)
        img = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mask = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
    return img, mask


@_register_aug("coarse_dropout")
def _aug_coarse_dropout(img, mask, rng, prob=0.2, hole_size=32, fill=0, **_):
    if rng.rand() < prob:
        h, w = img.shape
        n = max(1, (h * w) // (hole_size * hole_size) // 8)
        for _ in range(n):
            y0 = rng.randint(0, max(1, h - hole_size))
            x0 = rng.randint(0, max(1, w - hole_size))
            img[y0:y0 + hole_size, x0:x0 + hole_size] = fill
    return img, mask


def build_augment(config_list, seed=None):
    """Compose a list of ``{"name": ..., **params}`` entries into one callable.

    Returns ``None`` when the list is empty so callers can skip augmentation.
    """
    if not config_list:
        return None
    rng = np.random.RandomState(seed) if seed else np.random
    steps = []
    for entry in config_list:
        entry = dict(entry)
        name = entry.pop("name")
        try:
            fn = AUGS[name]
        except KeyError:
            raise ValueError(f"unknown augmentation '{name}'. choose from {sorted(AUGS)}") from None
        steps.append((fn, entry))

    def pipeline(img, mask):
        for fn, params in steps:
            img, mask = fn(img, mask, rng=rng, **params)
        return img, mask

    return pipeline


def load_coco(json_path):
    """Load the COCO annotation file and index annotations by image id.

    Returns (samples, file_names) where samples is a list of dicts with keys
    ``file_name`` and ``anns`` (list of COCO annotation dicts), and
    file_names is the sorted list of unique JPEG file names.
    """
    with open(json_path) as f:
        coco = json.load(f)
    anns_by_img = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)
    samples = [
        {"id": im["id"], "file_name": im["file_name"], "anns": anns_by_img.get(im["id"], [])}
        for im in coco["images"]
    ]
    file_names = sorted({s["file_name"] for s in samples})
    return samples, file_names


def anns_to_mask(anns, h=IMG_SIZE, w=IMG_SIZE):
    """Rasterize a list of COCO polygon annotations into one binary mask."""
    mask = np.zeros((h, w), dtype=np.uint8)
    for ann in anns:
        rles = mask_utils.frPyObjects(ann["segmentation"], h, w)
        mask |= mask_utils.decode(mask_utils.merge(rles))
    return mask


def split_by_file(samples, file_names, val_frac=0.1, seed=42):
    """Split annotated samples into train/val by underlying JPEG file.

    All annotator passes over the same observation land on the same side of
    the split, so validation measures generalization to unseen observations.
    """
    rng = random.Random(seed)
    files = list(file_names)
    rng.shuffle(files)
    n_val = max(1, int(len(files) * val_frac))
    val_files = set(files[:n_val])
    train = [s for s in samples if s["file_name"] not in val_files]
    val = [s for s in samples if s["file_name"] in val_files]
    return train, val, val_files


def read_gray(path):
    """Read a JPEG as a single-channel uint8 array."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def normalize(img_u8):
    """uint8 grayscale -> float32 tensor-ready array, standardized."""
    x = img_u8.astype(np.float32) / 255.0
    return (x - NORM_MEAN) / NORM_STD


class FilamentCropDataset(Dataset):
    """Random filament-biased crops from annotated samples.

    Each __getitem__ picks a random annotated sample, rasterizes its mask,
    and cuts a crop. With probability ``pos_bias`` the crop is centered near
    a randomly chosen filament (with jitter); otherwise the center is uniform
    over the frame. Light photometric and geometric augmentation is applied.
    """

    def __init__(self, samples, image_dir, crop=512, length=2000, pos_bias=0.85,
                 augment_fn=None, seed=None):
        self.samples = samples
        self.image_dir = Path(image_dir)
        self.crop = crop
        self.length = length
        self.pos_bias = pos_bias
        self.augment_fn = augment_fn
        self.seed = seed
        self._cache = {}  # small per-worker cache: sample idx -> (img, mask)

    def __len__(self):
        return self.length

    def _load(self, idx):
        if idx in self._cache:
            return self._cache[idx]
        s = self.samples[idx]
        img = read_gray(self.image_dir / s["file_name"])
        mask = anns_to_mask(s["anns"])
        if len(self._cache) > 24:  # bound worker memory (~4.5 MB per entry)
            self._cache.pop(next(iter(self._cache)))
        self._cache[idx] = (img, mask)
        return img, mask

    def __getitem__(self, _):
        rng = np.random
        s_idx = rng.randint(len(self.samples))
        img, mask = self._load(s_idx)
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
        mask_c = mask[y0:y0 + c, x0:x0 + c].copy()

        if self.augment_fn is not None:
            img_c, mask_c = self.augment_fn(img_c, mask_c)

        x = torch.from_numpy(normalize(img_c))[None]  # (1, H, W)
        y = torch.from_numpy(mask_c.astype(np.float32))[None]
        return x, y


class FilamentValDataset(Dataset):
    """Deterministic tiled crops over validation samples (no augmentation).

    Tiles each annotated sample into a fixed grid and keeps tiles that
    contain filament pixels plus a fixed share of empty tiles, so the
    validation loss/Dice reflect both detection and false-positive behavior.
    """

    def __init__(self, samples, image_dir, crop=512, empty_keep=0.15, seed=42):
        self.image_dir = Path(image_dir)
        self.crop = crop
        self.index = []  # (sample, x0, y0)
        rng = random.Random(seed)
        step = crop
        for s in samples:
            mask = anns_to_mask(s["anns"])
            for y0 in range(0, IMG_SIZE, step):
                for x0 in range(0, IMG_SIZE, step):
                    has_fg = mask[y0:y0 + crop, x0:x0 + crop].any()
                    if has_fg or rng.random() < empty_keep:
                        self.index.append((s, x0, y0))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        s, x0, y0 = self.index[i]
        img = read_gray(self.image_dir / s["file_name"])
        mask = anns_to_mask(s["anns"])
        c = self.crop
        img_c = img[y0:y0 + c, x0:x0 + c]
        mask_c = mask[y0:y0 + c, x0:x0 + c]
        x = torch.from_numpy(normalize(img_c))[None]
        y = torch.from_numpy(mask_c.astype(np.float32))[None]
        return x, y


# ── Refiner utilities (ported from best_version.ipynb) ──────────────────────

def square_bounds(mask: np.ndarray, context: float = 1.8, minimum: int = 96) -> tuple:
    """Return ``(x0, y0, x1, y1)`` of a square crop with context around a mask.
    
    The crop is made square (side = max(h, w) * context, clamped to image bounds)
    so the refiner receives spatially uniform context around the filament.
    ``minimum`` ensures the crop is never smaller than that many pixels.
    """
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    h, w = y1 - y0, x1 - x0
    side = int(max(h, w) * context)
    side = max(side, minimum)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    half = side // 2
    H, W = mask.shape
    x0 = max(0, cx - half)
    y0 = max(0, cy - half)
    x1 = min(W, x0 + side)
    y1 = min(H, y0 + side)
    # re-adjust in case clamping made it non-square
    side = max(x1 - x0, y1 - y0)
    x1 = min(W, x0 + side)
    y1 = min(H, y0 + side)
    # final shift to maximize area
    if x1 - x0 < side and x0 > 0:
        x0 = max(0, x1 - side)
    if y1 - y0 < side and y0 > 0:
        y0 = max(0, y1 - side)
    return x0, y0, x1, y1


def masks_to_boxes(masks: np.ndarray) -> np.ndarray:
    """Compute axis-aligned bounding boxes from an instance mask array.

    Args:
        masks: (N, H, W) binary array of instance masks.

    Returns:
        (N, 4) array of ``[x0, y0, x1, y1]`` boxes.
    """
    N = masks.shape[0]
    boxes = np.zeros((N, 4), dtype=np.int32)
    for i in range(N):
        ys, xs = np.where(masks[i] > 0)
        if len(xs) == 0:
            continue
        boxes[i] = [xs.min(), ys.min(), xs.max(), ys.max()]
    return boxes


def merge_overlaps(masks: np.ndarray, iou_thresh: float = 0.35) -> np.ndarray:
    """Merge instance masks that overlap above ``iou_thresh``.

    Builds a graph where two instances are adjacent if their IoU exceeds
    the threshold, then merges each connected component. This mirrors the
    IoU-graph merging from the two-stage pipeline.
    
    Args:
        masks: (N, H, W) binary array of instance masks.
        iou_thresh: IoU threshold for considering two masks adjacent.

    Returns:
        (M, H, W) binary array of merged instance masks.
    """
    if masks.shape[0] == 0:
        return masks
    N = masks.shape[0]
    adj = {i: set() for i in range(N)}
    for i in range(N):
        for j in range(i + 1, N):
            inter = (masks[i] & masks[j]).sum()
            union = (masks[i] | masks[j]).sum()
            iou = inter / max(union, 1)
            if iou > iou_thresh:
                adj[i].add(j)
                adj[j].add(i)
    visited = set()
    groups = []
    for i in range(N):
        if i in visited:
            continue
        stack = [i]
        group = []
        while stack:
            n = stack.pop()
            if n in visited:
                continue
            visited.add(n)
            group.append(n)
            for nb in adj[n]:
                if nb not in visited:
                    stack.append(nb)
        groups.append(group)
    merged = np.zeros((len(groups), *masks.shape[1:]), dtype=np.uint8)
    for gi, g in enumerate(groups):
        for n in g:
            merged[gi] |= masks[n]
    return merged


class RefinerCropDataset(Dataset):
    """Creates 256x256 crops around each filament for refiner training.

    For every ground-truth filament in the dataset, ``square_bounds()``
    extracts a square crop with 1.8x context, resized to ``crop_size``.
    The crop is RGB (3-channel, grayscale replicated) with ImageNet
    normalization applied inside the model, so the dataset returns raw
    normalized grayscale values (channel replicated).
    """

    def __init__(self, samples, image_dir, crop_size=256, context=1.8,
                 augment_fn=None):
        self.samples = samples
        self.image_dir = Path(image_dir)
        self.crop_size = crop_size
        self.context = context
        self.augment_fn = augment_fn
        self.index = []
        for s in samples:
            mask = anns_to_mask(s["anns"])
            instances = label(mask)
            for inst_id in range(1, instances.max() + 1):
                inst = (instances == inst_id)
                bnds = square_bounds(inst.astype(np.uint8), context=self.context)
                self.index.append((s, bnds))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        s, (x0, y0, x1, y1) = self.index[i]
        img = read_gray(self.image_dir / s["file_name"])
        mask = anns_to_mask(s["anns"])
        crop_img = img[y0:y1, x0:x1]
        crop_mask = mask[y0:y1, x0:x1].astype(np.float32)
        # Resize to crop_size (keep img as uint8 for augmentation compat)
        crop_img = cv2.resize(crop_img, (self.crop_size, self.crop_size),
                              interpolation=cv2.INTER_LINEAR)
        crop_mask = cv2.resize(crop_mask, (self.crop_size, self.crop_size),
                               interpolation=cv2.INTER_NEAREST)
        if self.augment_fn is not None:
            crop_img, crop_mask = self.augment_fn(crop_img, (crop_mask * 255).astype(np.uint8))
            crop_mask = crop_mask.astype(np.float32) / 255.0
        # Normalize: channel-wise normalization to ~[-1, 1]
        crop_img = normalize(crop_img)
        # Replicate grayscale to 3 channels (model expects RGB)
        img_3ch = np.stack([crop_img] * 3, axis=0)
        x = torch.from_numpy(img_3ch.astype(np.float32))
        y = torch.from_numpy(crop_mask.astype(np.float32))[None]
        return x, y


class FilamentFullFrameDataset(Dataset):
    """Full 2048x2048 images without cropping.

    Used for Stage 2 fine-tuning after crop-based training. Each sample
    returns the entire image and its full-resolution mask, so the model
    learns to predict coherent full-frame segmentations without tile
    boundary artifacts.
    """

    def __init__(self, samples, image_dir, augment_fn=None):
        self.samples = samples
        self.image_dir = Path(image_dir)
        self.augment_fn = augment_fn

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = read_gray(self.image_dir / s["file_name"])
        mask = anns_to_mask(s["anns"])
        if self.augment_fn is not None:
            img, mask = self.augment_fn(img, mask)
        x = torch.from_numpy(normalize(img))[None]
        y = torch.from_numpy(mask.astype(np.float32))[None]
        return x, y
