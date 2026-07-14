"""Multi-checkpoint probability-averaging ensemble (Improvement C).

Averages the full-frame probability maps of several trained models *before*
thresholding, then runs the standard post-processing once on the blended map.
Architecturally diverse members (U-Net skip connections vs. DeepLab ASPP vs.
SCSSNet) make complementary errors, so the average is more reliable than any
single member.

This module is also the **universal inference entry point** for the
improvement package — with a single ``--ckpts`` entry it reduces to plain
inference, but additionally supports:

* spine-head checkpoints (``model.out_channels == 2``) — the filament channel
  is sliced automatically,
* photometric preprocessing (``--preprocess flatten`` — must match training),
* per-station thresholds (``--thr station``, see ``station_threshold``),
* orientation-aware fragment stitching (``--stitch``).

How to run
----------
::

    # single model, with stitching + station thresholds (no retraining needed)
    python -m improvement.ensemble --ckpts runs/unet_r34/best.pt \\
        --thr station --stitch --out submission_stitched.csv

    # 3-model ensemble with custom weights
    python -m improvement.ensemble \\
        --ckpts runs/unetpp_r34/best.pt runs/dl3p_r34/best.pt runs/unet_r34/best.pt \\
        --weights 1.0 1.0 0.7 --thr otsu --out submission_ensemble.csv

Each member uses its own checkpoint-embedded config for tiling/TTA/scales.
Post-processing (threshold, min area, closing, merging) comes from the FIRST
member's config unless overridden on the CLI.
"""

import argparse
import csv
import dataclasses
from pathlib import Path

import torch
import torch.nn as nn

from src.config import TEST_IMAGES
from src.dataset import read_gray
from src.infer import PostProcessor, build_predictor, encode_rle, load_model
from src.model import get_device

from .preprocess import PREPROCESS_MODES, build_preprocess
from .station_threshold import DEFAULT_JSON, StationThresholds
from .stitching import stitch_instances


class FilamentChannel(nn.Module):
    """Adapter exposing only the filament channel of a multi-head model.

    Spine-auxiliary models output (B, 2, H, W); the sliding-window predictor
    expects a single logit channel, so channel 0 is sliced here.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)[:, :1]


def load_members(ckpt_paths, device, config_path=None):
    """Load checkpoints into (predictor-ready model, config) pairs."""
    members = []
    for path in ckpt_paths:
        model, cfg = load_model(path, device, config_path)
        if cfg.model.out_channels > 1:
            model = FilamentChannel(model).eval().to(device)
        members.append((model, cfg))
        print(f"  loaded {path}: {cfg.model.arch}/{cfg.model.encoder} "
              f"(out_channels={cfg.model.out_channels})")
    return members


@torch.no_grad()
def ensemble_probability(predictors, weights, img_u8):
    """Weighted mean of the members' full-frame probability maps."""
    total = None
    for predictor, w in zip(predictors, weights):
        p = predictor(img_u8) * w
        total = p if total is None else total + p
    return total / sum(weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True,
                    help="one or more checkpoints to ensemble")
    ap.add_argument("--weights", nargs="*", type=float, default=None,
                    help="per-member weights (default: uniform)")
    ap.add_argument("--images", default=str(TEST_IMAGES))
    ap.add_argument("--out", default="submission_ensemble.csv")
    ap.add_argument("--config", default=None, help="config override for all members")
    ap.add_argument("--thr", default=None,
                    help="float | 'otsu' | 'station' (default: first member's config)")
    ap.add_argument("--station-json", default=str(DEFAULT_JSON))
    ap.add_argument("--min-area", type=int, default=None)
    ap.add_argument("--close-kernel", type=int, default=None)
    ap.add_argument("--preprocess", default="none", choices=PREPROCESS_MODES,
                    help="photometric preprocessing (must match training)")
    ap.add_argument("--stitch", action="store_true",
                    help="orientation-aware fragment stitching")
    ap.add_argument("--stitch-gap", type=int, default=40)
    ap.add_argument("--stitch-angle", type=float, default=30.0)
    args = ap.parse_args()

    device = get_device()
    members = load_members(args.ckpts, device, args.config)
    weights = args.weights or [1.0] * len(members)
    if len(weights) != len(members):
        raise SystemExit(f"--weights needs {len(members)} values, got {len(weights)}")
    predictors = [build_predictor(m, cfg, device) for m, cfg in members]

    # Post-processing config comes from the first member, plus CLI overrides.
    pp_cfg = members[0][1].postprocess
    if args.min_area is not None:
        pp_cfg = dataclasses.replace(pp_cfg, min_area=args.min_area)
    if args.close_kernel is not None:
        pp_cfg = dataclasses.replace(pp_cfg, close_kernel=args.close_kernel)

    station_thr = None
    if args.thr == "station":
        station_thr = StationThresholds(args.station_json)
    elif args.thr == "otsu":
        pp_cfg = dataclasses.replace(pp_cfg, threshold="otsu")
    elif args.thr is not None:
        pp_cfg = dataclasses.replace(pp_cfg, threshold=float(args.thr))

    preprocess_fn = build_preprocess(args.preprocess)
    image_paths = sorted(Path(args.images).glob("*.jpeg"))
    print(f"{len(image_paths)} frames, {len(members)} members, device {device}, "
          f"thr={args.thr or pp_cfg.threshold} preprocess={args.preprocess} "
          f"stitch={args.stitch}")

    rows = []
    for i, path in enumerate(image_paths, 1):
        img = read_gray(path)
        if preprocess_fn is not None:
            img = preprocess_fn(img)
        prob = ensemble_probability(predictors, weights, img)

        cfg_i = pp_cfg
        if station_thr is not None:
            cfg_i = dataclasses.replace(pp_cfg, threshold=station_thr.get(path.stem))
        instances = PostProcessor(cfg_i)(prob, img)

        if args.stitch and len(instances) > 1:
            instances = stitch_instances(instances, max_gap=args.stitch_gap,
                                         max_angle=args.stitch_angle)

        for j, inst in enumerate(instances, 1):
            rows.append((f"{path.stem}_{j}", encode_rle(inst)))
        print(f"[{i}/{len(image_paths)}] {path.stem}: {len(instances)} filaments",
              flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filament_id", "segmentation_rle"])
        w.writerows(rows)
    print(f"wrote {len(rows)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
