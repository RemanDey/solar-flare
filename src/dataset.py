"""Dataset utilities for the Solar Filament Segmentation Challenge 2026.

The ground truth is a COCO-format JSON where each "image" entry is one
annotator's pass over one H-alpha observation (the same JPEG file may appear
under several image ids, one per annotator batch). Per the competition data
description, each annotated sample is treated as an independent training
sample.

Filaments cover ~0.1% of a 2048x2048 frame, so training uses random crops at
native resolution, biased towards crop centers that contain filaments.
"""

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils
from torch.utils.data import Dataset

IMG_SIZE = 2048

# Grayscale normalization applied everywhere (training and inference).
NORM_MEAN = 0.396
NORM_STD = 0.174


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
                 augment=True, seed=None):
        self.samples = samples
        self.image_dir = Path(image_dir)
        self.crop = crop
        self.length = length
        self.pos_bias = pos_bias
        self.augment = augment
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

        if self.augment:
            img_c, mask_c = self._augment(img_c, mask_c, rng)

        x = torch.from_numpy(normalize(img_c))[None]  # (1, H, W)
        y = torch.from_numpy(mask_c.astype(np.float32))[None]
        return x, y

    @staticmethod
    def _augment(img, mask, rng):
        # Dihedral flips/rotations (filaments have no canonical orientation
        # for the binary task).
        k = rng.randint(4)
        if k:
            img, mask = np.rot90(img, k).copy(), np.rot90(mask, k).copy()
        if rng.rand() < 0.5:
            img, mask = np.fliplr(img).copy(), np.fliplr(mask).copy()
        # Photometric jitter: ground-based seeing varies a lot between sites.
        if rng.rand() < 0.7:
            gamma = rng.uniform(0.8, 1.25)
            lut = ((np.arange(256) / 255.0) ** gamma * 255).astype(np.uint8)
            img = lut[img]
        if rng.rand() < 0.7:
            alpha = rng.uniform(0.85, 1.15)
            beta = rng.uniform(-15, 15)
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        if rng.rand() < 0.3:
            img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.0))
        return img, mask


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
