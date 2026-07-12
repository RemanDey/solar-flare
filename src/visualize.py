"""Render qualitative overlays of predicted filament instances.

Reads a submission CSV, decodes the RLE instances for a few frames, and
writes PNG overlays (each instance in a distinct color) for visual
inspection of the predicted morphology.

Usage:
    python -m src.visualize --csv submission.csv --images MAGFiLO_1.0_Kaggle_2026/test/test_images --n 6
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

from .dataset import IMG_SIZE, read_gray

# Distinct BGR colors cycled across instances of one frame.
COLORS = [(0, 0, 255), (0, 165, 255), (0, 255, 255), (0, 255, 0),
          (255, 255, 0), (255, 0, 0), (255, 0, 255), (128, 0, 255)]


def load_submission(csv_path):
    """submission.csv -> {image_stem: [rle_counts, ...]}"""
    per_image = defaultdict(list)
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            stem = row["filament_id"].rsplit("_", 1)[0]
            per_image[stem].append(row["segmentation_rle"])
    return per_image


def overlay_frame(img_u8, rle_list, alpha=0.45):
    """Blend colored instance masks over the grayscale frame."""
    rgb = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
    for i, counts in enumerate(rle_list):
        rle = {"size": [IMG_SIZE, IMG_SIZE], "counts": counts.encode("ascii")}
        m = mask_utils.decode(rle).astype(bool)
        color = np.array(COLORS[i % len(COLORS)], dtype=np.float32)
        rgb[m] = ((1 - alpha) * rgb[m] + alpha * color).astype(np.uint8)
    return rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="submission.csv")
    ap.add_argument("--images", default="MAGFiLO_1.0_Kaggle_2026/test/test_images")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--n", type=int, default=6, help="number of frames to render")
    args = ap.parse_args()

    per_image = load_submission(args.csv)
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    # Render the frames with the most detections (most informative visually).
    stems = sorted(per_image, key=lambda s: -len(per_image[s]))[: args.n]
    for stem in stems:
        img = read_gray(Path(args.images) / f"{stem}.jpeg")
        vis = overlay_frame(img, per_image[stem])
        out = out_dir / f"{stem}_pred.png"
        cv2.imwrite(str(out), cv2.resize(vis, (1024, 1024)))
        print(f"{out} ({len(per_image[stem])} instances)")


if __name__ == "__main__":
    main()
