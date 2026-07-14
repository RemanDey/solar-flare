# Improvement Package

Implementation of the advancements from [`../Improvements.md`](../Improvements.md).
Nothing in `src/` was modified — every module here builds on top of it. Run all
commands from the repo root.

## What's inside

| File | Improvement | Needs retraining? |
|------|-------------|-------------------|
| `ensemble.py` | (C) multi-checkpoint probability ensemble + universal inference CLI | no |
| `stitching.py` | (E) orientation-aware fragment stitching | no |
| `station_threshold.py` | (H) per-GONG-station threshold calibration | no |
| `ema.py` | (F) exponential moving average of weights | yes |
| `spine.py` | (B) spine-polyline auxiliary head | yes |
| `soft_labels.py` | (D) multi-annotator consensus soft labels | yes |
| `preprocess.py` | (I) limb-darkening flattening + disk CLAHE | yes (train + infer must match) |
| `train_improved.py` | training entry point wiring B/D/F/I together | — |

The refiner (Improvement A) is already implemented in `src/refiner.py`; it only
needs to be trained (see step 2 below).

## Recommended run order (on the GPU machine)

### 1. No-retrain wins first — works with existing checkpoints today

```bash
# calibrate per-station thresholds on the validation split
python -m improvement.station_threshold --ckpt runs/unet_r34/best.pt

# submission with station thresholds + fragment stitching
python -m improvement.ensemble --ckpts runs/unet_r34/best.pt \
    --thr station --stitch --out submission_stitched.csv

# 2-3 model ensemble (use whichever best.pt checkpoints exist)
python -m improvement.ensemble \
    --ckpts runs/unetpp_r34/best.pt runs/dl3p_r34/best.pt runs/unet_r34/best.pt \
    --thr otsu --stitch --out submission_ensemble.csv
```

### 2. Train the CropUNet refiner (code already in `src/`)

```bash
python -m src.train --train-refiner --refiner-epochs 8 --refiner-out runs/refiner
python -m src.infer --ckpt runs/unet_r34/best.pt --refine crop_unet
```

### 3. Retrain with the new training improvements

```bash
# spine auxiliary head + EMA, 80 epochs (recommended first retrain)
python -m improvement.train_improved --config configs/unetpp.yaml \
    --name unetpp_spine_ema --epochs 80 --ema-decay 0.999 \
    --spine --spine-weight 0.3

# soft-label variant (mutually exclusive with --spine)
python -m improvement.train_improved --config configs/unet_resnet34.yaml \
    --name unet_soft_ema --epochs 80 --ema-decay 0.999 --soft-labels

# optional: limb-darkening flattening (must repeat the flag at inference!)
python -m improvement.train_improved --config configs/unet_resnet34.yaml \
    --name unet_flat --epochs 80 --preprocess flatten
```

Sanity-check any command without training via `--dry-run`.

### 4. Inference for retrained models

Spine checkpoints output 2 channels, so use the ensemble CLI (works with a
single checkpoint too):

```bash
python -m improvement.ensemble --ckpts runs/unetpp_spine_ema/best.pt \
    --thr station --stitch --out submission_improved.csv

# if trained with --preprocess flatten:
python -m improvement.ensemble --ckpts runs/unet_flat/best.pt \
    --preprocess flatten --out submission_flat.csv
```

Non-spine checkpoints remain fully compatible with `src.infer` / `src.evaluate`.

## Key parameters to sweep on validation

| Parameter | Where | Range |
|-----------|-------|-------|
| `--stitch-gap` / `--stitch-angle` | `ensemble.py` | 25–60 px / 20–40° |
| `--spine-weight` | `train_improved.py` | 0.2–0.5 |
| `--ema-decay` | `train_improved.py` | 0.999–0.9995 (longer runs → higher) |
| ensemble `--weights` | `ensemble.py` | proportional to each member's val Dice |
| threshold grid | `station_threshold.py` | 0.35–0.70 (default) |

## Design notes

- **Checkpoint compatibility:** `train_improved.py` saves the same
  `{"model", "epoch", "val_dice", "config"}` dict as `src.train`, so all
  existing tooling loads these checkpoints. When `--ema-decay > 0`, the saved
  weights are the EMA weights (they are what gets validated).
- **Spine + augmentation:** the filament and spine masks are bit-packed into a
  single uint8 plane so the existing `src.dataset` augmentation registry
  transforms both in lockstep.
- **Soft labels:** validation stays per-annotator (hard masks), so val Dice
  remains comparable with baseline runs.
- **Preprocessing symmetry:** `--preprocess` changes the image distribution;
  the same mode must be passed to `improvement.ensemble` at inference.
