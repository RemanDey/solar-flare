# Solar Filament Segmentation — Challenge 2026

Automated segmentation of solar filaments from GONG H-alpha observations
(MAGFiLO dataset), producing per-filament instance masks encoded as COCO RLE.

## Pipeline overview

```
H-alpha JPEG (2048x2048, grayscale)
        │
        ▼
 ① Preprocessing ── normalize to zero-mean/unit-variance grayscale
        │
        ▼
 ② U-Net (ResNet-34 encoder, ImageNet-pretrained, 1-channel input)
    trained on 512x512 random crops at native resolution,
    biased so ~85% of crops contain filament pixels
        │
        ▼
 ③ Sliding-window inference ── 512x512 tiles, 50% overlap,
    Hann-window blended probability map over the full frame
        │
        ▼
 ④ Post-processing ── threshold → morphological closing (bridges gaps so
    one filament isn't split into fragments) → connected components →
    drop tiny components → per-instance masks (original, unclosed pixels)
        │
        ▼
 ⑤ COCO RLE encoding ── submission.csv (filament_id, segmentation_rle)
```

### Design decisions

* **Native resolution, cropped training.** Filaments cover ~0.1% of the
  frame and their barbs are a few pixels wide; downscaling the 2048² frames
  destroys exactly the fine structure the challenge rewards. We instead
  train on 512² crops sampled at full resolution, with sampling biased
  toward annotated filaments (85%) but retaining random crops so the model
  also sees the off-disk background, the limb, and quiet-sun texture.
* **Multi-annotator handling.** The same observation may be annotated by up
  to three experts; per the data description each annotated sample is used
  as an independent training sample, which acts as natural label smoothing
  in regions where experts disagree.
* **Leak-free validation.** The train/val split is by underlying
  observation file, so all annotator passes of one observation stay on one
  side of the split.
* **Loss.** Dice loss + 0.5·BCE (pos_weight = 3) — Dice drives overlap (the
  primary metric), BCE stabilizes early training under heavy class
  imbalance.
* **Augmentation.** Dihedral flips/rotations plus photometric jitter
  (gamma, contrast/brightness, slight blur) to mimic the varying seeing
  conditions across the six GONG ground stations.
* **Fragmentation control.** Connected components are computed on a
  morphologically *closed* copy of the binary mask, so nearby fragments of
  one filament are reported as a single instance — but each instance keeps
  only its original mask pixels, so the closing never adds false-positive
  area. Components under `min_area` pixels are discarded as noise.

## Results

Trained 20 epochs (U-Net, ResNet-34 encoder, 512² filament-biased crops,
Dice + 0.5·BCE). Post-processing parameters selected by grid sweep on 25
held-out observations; final numbers below are on the full held-out
validation split (113 annotated samples, 70 observations never seen in
training), at full-frame resolution:

| Metric | Value |
|--------|-------|
| Mean Dice | **0.662** |
| Median Dice | 0.686 |
| 25th-percentile Dice | 0.595 |
| GT filaments split across >1 prediction (fragmentation) | 66 / ~800 |
| Predictions merging >1 GT filament | 11 |
| Post-processing | thr 0.6, min area 60 px, closing kernel 7 |

The test submission (`submission.csv`) contains 2,195 predicted filaments
across 179 of 180 test frames (the one empty frame, `20200310113230Ch`,
is a quiet-sun observation from the 2020 solar minimum where the model
predicts no filament anywhere with probability > 0.05 — a true negative).

Qualitative overlays of predicted instances are in `figures/`:

![example prediction](figures/20140420195854Bh_pred.png)

## Repository layout

| File | Purpose |
|------|---------|
| `src/dataset.py` | COCO loading, mask rasterization, train/val crop datasets |
| `src/model.py` | U-Net factory (segmentation-models-pytorch) + device selection |
| `src/train.py` | Training loop, checkpointing, per-epoch validation Dice |
| `src/infer.py` | Sliding-window inference, instance extraction, RLE, submission CSV |
| `src/evaluate.py` | Full-frame validation: Dice distribution + one-to-many / many-to-one stats |

## Reproducing

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# place the extracted dataset at ./MAGFiLO_1.0_Kaggle_2026/

# train (checkpoints -> runs/unet_r34/)
python -m src.train --epochs 30 --steps-per-epoch 350 --batch-size 6

# validate at full-frame level (Dice + fragmentation diagnostics)
python -m src.evaluate --ckpt runs/unet_r34/best.pt

# generate the submission
python -m src.infer --ckpt runs/unet_r34/best.pt --out submission.csv
```

Runs on CUDA, Apple Silicon (MPS), or CPU — auto-detected.
