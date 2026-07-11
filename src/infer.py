"""Full-frame inference, post-processing, and submission generation.

Usage:
    python -m src.infer --ckpt runs/unet_r34/best.pt --out submission.csv

Pipeline per 2048x2048 test frame:
  1. Sliding-window prediction (overlapping tiles, blended probabilities).
  2. Threshold to a binary mask.
  3. Instance extraction: connected components on a morphologically closed
     copy of the mask (closing bridges small gaps so one filament is not
     reported as several fragments), with the original mask pixels kept as
     the reported segmentation. Components below a minimum area are dropped.
  4. Each instance is encoded as COCO RLE counts.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils

from .dataset import IMG_SIZE, normalize, read_gray
from .model import build_model, get_device


def make_blend_window(tile):
    """2D Hann-like weight so overlapping tile predictions blend smoothly."""
    w = np.hanning(tile).astype(np.float32) + 1e-2
    return np.outer(w, w)


@torch.no_grad()
def predict_full(model, img_u8, device, tile=512, overlap=256, batch_size=8):
    """Sliding-window probability map for one full frame."""
    x = normalize(img_u8)
    step = tile - overlap
    starts = list(range(0, IMG_SIZE - tile + 1, step))
    if starts[-1] != IMG_SIZE - tile:
        starts.append(IMG_SIZE - tile)

    prob = np.zeros((IMG_SIZE, IMG_SIZE), np.float32)
    weight = np.zeros((IMG_SIZE, IMG_SIZE), np.float32)
    win = make_blend_window(tile)

    coords = [(y0, x0) for y0 in starts for x0 in starts]
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        batch = np.stack([x[y0:y0 + tile, x0:x0 + tile] for y0, x0 in chunk])
        t = torch.from_numpy(batch)[:, None].to(device)
        p = torch.sigmoid(model(t)).squeeze(1).float().cpu().numpy()
        for (y0, x0), pm in zip(chunk, p):
            prob[y0:y0 + tile, x0:x0 + tile] += pm * win
            weight[y0:y0 + tile, x0:x0 + tile] += win
    return prob / np.maximum(weight, 1e-6)


def extract_instances(prob, thr=0.5, min_area=60, close_kernel=7):
    """Binary mask -> list of per-filament instance masks.

    Connected components are computed on a closed copy of the mask so that
    nearby fragments of one filament merge into a single instance, but each
    instance keeps only its original (unclosed) pixels.
    """
    binary = (prob > thr).astype(np.uint8)
    if close_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    else:
        closed = binary
    n, labels = cv2.connectedComponents(closed, connectivity=8)
    instances = []
    for lbl in range(1, n):
        inst = ((labels == lbl) & (binary > 0)).astype(np.uint8)
        if inst.sum() >= min_area:
            instances.append(inst)
    return instances


def encode_rle(inst_mask):
    """Binary instance mask -> COCO RLE counts string."""
    rle = mask_utils.encode(np.asfortranarray(inst_mask))
    return rle["counts"].decode("ascii")


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    a = ckpt.get("args", {})
    model = build_model(a.get("arch", "unet"), a.get("encoder", "resnet34"))
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/unet_r34/best.pt")
    ap.add_argument("--images", default="MAGFiLO_1.0_Kaggle_2026/test/test_images")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--min-area", type=int, default=60)
    ap.add_argument("--close-kernel", type=int, default=7)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=256)
    args = ap.parse_args()

    device = get_device()
    model = load_model(args.ckpt, device)
    image_paths = sorted(Path(args.images).glob("*.jpeg"))
    print(f"{len(image_paths)} test frames, device {device}")

    rows = []
    for i, path in enumerate(image_paths, 1):
        img = read_gray(path)
        prob = predict_full(model, img, device, tile=args.tile, overlap=args.overlap)
        instances = extract_instances(prob, args.thr, args.min_area, args.close_kernel)
        stem = path.stem
        for j, inst in enumerate(instances, 1):
            rows.append((f"{stem}_{j}", encode_rle(inst)))
        print(f"[{i}/{len(image_paths)}] {stem}: {len(instances)} filaments", flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filament_id", "segmentation_rle"])
        w.writerows(rows)
    print(f"wrote {len(rows)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
