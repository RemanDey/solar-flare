# Solar Filament Segmentation — Challenge 2026

> Automated segmentation of solar filaments from GONG H-alpha observations
> (MAGFiLO dataset), producing **per-filament instance masks** encoded as
> COCO Run-Length-Encoding (RLE) for the competition submission.

This repository trains a fully convolutional segmentation network and turns its
per-pixel probability map into a row-per-filament submission CSV. The whole
pipeline is **configuration-driven**: the model architecture, loss, augmentation,
post-processing and training hyperparameters are all selected from a single
`Config` object — switching between U-Net, DeepLabV3+, etc. requires **no source
edits**, only a different config file or CLI flag.

---

## Table of contents

1. [Overview](#1-overview)
2. [Dataset & environment setup](#2-dataset--environment-setup)
3. [Pipeline at a glance](#3-pipeline-at-a-glance)
4. [Configuration system](#4-configuration-system)
   - [Config fields reference](#41-config-fields-reference)
   - [Pre-made configs](#42-pre-made-configs)
5. [Module reference (how to run each)](#5-module-reference-how-to-run-each)
6. [Reproducing a run](#6-reproducing-a-run)
7. [Switching models (no code changes)](#7-switching-models-no-code-changes)
8. [Loss, augmentation & post-processing details](#8-loss-augmentation--post-processing-details)
 9. [Tips & troubleshooting](#9-tips--troubleshooting)
10. [Submission format](#10-submission-format)
11. [Results](#11-results)
12. [File layout](#12-file-layout)

---

## 1. Overview

Solar filaments are cool, dense plasma structures suspended above the solar
surface by magnetic fields. In H-alpha images they appear as dark, elongated
regions. The challenge is to segment each filament as a *connected instance*
(rather than one global mask), rewarding both pixel-level accuracy (Dice / IoU)
and structural continuity (no fragmentation, no over-merging).

Key properties of this implementation:

* **Native-resolution cropped training.** Filaments occupy ~0.1% of a 2048²
  frame and their barbs are only a few pixels wide; training on full-resolution
  crops (not downscaled frames) preserves that fine structure.
* **Config-driven everything.** One `Config` dataclass selects the model, loss,
  augmentation, inference strategy and post-processing. See §4.
* **Pluggable components.** Models, losses, augmentations and post-processors
  are registered in dictionaries (`ARCHS`, `LOSSES`, `AUGS`, `POSTPROCS`), so
  adding a new one is a single function + decorator — no edits to the training
  or inference loops.
* **Optional accuracy boosters.** Test-time augmentation (TTA), multi-scale
  fusion, scSE decoder attention, Focal/Tversky losses, DenseCRF boundary
  refinement — all toggled from config.

---

## 2. Dataset & environment setup

1. Download the competition data (`kaggle competitions download -c
   filament-segmentation-2026`) and extract it so the layout is:

   ```
   MAGFiLO_1.0_Kaggle_2026/
   ├── train/
   │   ├── train_images/
   │   └── MAGFiLO_1.0_Annotations_kaggle2026_train.json
   └── test/
       └── test_images/
   ```

   The dataset root is configured in `src/config.py` (`DATA_ROOT`, `TRAIN_JSON`,
   `TRAIN_IMAGES`, `TEST_IMAGES`). Change those constants if your layout differs.

2. Create the environment and install dependencies:

   ```bash
   python -m venv .venv && .venv/bin/pip install -r requirements.txt
   ```

   `requirements.txt` includes `pydensecrf`, a **hard dependency** used only when
   `postprocess.refine: crf` is enabled. If it fails to compile in your
   environment, the rest of the pipeline still imports and runs (the import is
   guarded inside `crf_refine` and only triggers when CRF is actually requested).

3. Run on CUDA, Apple Silicon (MPS) or CPU — the device is auto-detected in
   `src/model.py:get_device()`.

---

## 3. Pipeline at a glance

```
H-alpha JPEG (2048×2048, grayscale)
        │
        ▼
 ① Preprocessing ── normalize grayscale to zero-mean / unit-variance
        │
        ▼
 ② Segmentation model ── U-Net / U-Net++ / DeepLabV3+ / FPN / PAN with a
    pluggable encoder (ResNet-34, EfficientNet-B4, …) and optional scSE
    decoder attention. Trained on random crops at native resolution, biased
    so ~85% of crops contain filament pixels.
        │
        ▼
 ③ Inference ── sliding-window probability map (512² tiles, 50% overlap,
    Hann-window blended). Optional test-time augmentation and/or multi-scale
    fusion, both config-driven.
        │
        ▼
 ④ Post-processing ── threshold → optional DenseCRF refinement → morphological
    closing (bridges gaps) → connected components → drop tiny components →
    keep each instance's original (unclosed) pixels.
        │
        ▼
 ⑤ Encoding ── per-instance masks → COCO RLE counts → submission.csv
    (filament_id, segmentation_rle)
```

---

## 4. Configuration system

All behaviour is described by `src/config.py:Config`, a dataclass composed of
nested dataclasses:

| Nested config | Controls |
|---|---|
| `ModelConfig` | architecture, encoder, attention |
| `LossConfig` | Dice / Focal / Tversky weights |
| `InferenceConfig` | tile size, overlap, TTA, multi-scale |
| `PostProcessConfig` | threshold, closing, min area, CRF |

A `Config` is produced in three ways, in increasing precedence:

1. **Defaults** — `Config()` reproduces the original U-Net / ResNet-34 setup.
   No file is required.
2. **YAML file** — `Config.from_yaml("configs/x.yaml")` (or `--config x.yaml`).
3. **CLI flags** — any flag (e.g. `--epochs 80`, `--arch unetpp`) overrides the
   loaded config for that run.

Trainings write the *resolved* config to `runs/<name>/config.yaml` (and `.json`),
so `infer` / `evaluate` can restore the exact architecture from the checkpoint
alone — you never pass `--config` at inference unless you want to override.

> **YAML float note:** PyYAML parses spellings like `3e-4` as *strings*. All
> config files here use the safe `3.0e-4` form, and `Config.from_dict` also
> coerces numeric fields defensively, so this never breaks training.

### 4.1 Config fields reference

**`model`**
| Field | Default | Meaning |
|---|---|---|
| `arch` | `unet` | One of `unet`, `unetpp`, `deeplabv3plus`, `fpn`, `pan` |
| `encoder` | `resnet34` | Any `segmentation_models_pytorch` encoder (e.g. `efficientnet-b4`, `resnet50`, `tu-convnext_tiny`) |
| `encoder_weights` | `imagenet` | Pretrained weights for the encoder |
| `decoder_attention` | `null` | `null` or `"scse"` (scSE in the decoder). Only supported by `unet` / `unetpp` |
| `in_channels` | `1` | Grayscale input |
| `out_channels` | `1` | Single foreground class |

**`loss`** (combined as a weighted `CompositeLoss`)
| Field | Default | Meaning |
|---|---|---|
| `dice_weight` | `1.0` | Weight of Dice loss (primary overlap metric) |
| `focal_weight` | `0.0` | Weight of Focal loss (handles class imbalance) |
| `focal_alpha` | `0.25` | Focal alpha |
| `focal_gamma` | `2.0` | Focal gamma |
| `tversky_weight` | `0.0` | Weight of Tversky loss (penalizes false negatives via `beta`) |
| `tversky_alpha` | `0.3` | Tversky alpha |
| `tversky_beta` | `0.7` | Tversky beta |

**`augment`** — list of `{"name": <aug>, **params}`. Registered names:
`flip_rot`, `gamma`, `contrast`, `blur`, `elastic`, `coarse_dropout`.

**`inference`**
| Field | Default | Meaning |
|---|---|---|
| `tile` | `512` | Sliding-window tile size |
| `overlap` | `256` | Tile overlap (step = `tile - overlap`) |
| `batch_size` | `8` | Tiles per forward pass at inference |
| `tta` | `false` | Enable test-time augmentation |
| `tta_transforms` | `[rot90, fliplr]` | Any of `rot90`, `rot180`, `fliplr`, `flipud` |
| `multi_scale` | `false` | Average predictions over `scales` |
| `scales` | `[1.0, 0.5]` | Scales to fuse when `multi_scale` is on |

**`postprocess`**
| Field | Default | Meaning |
|---|---|---|
| `threshold` | `0.5` | Probability cutoff for the binary mask |
| `close_kernel` | `7` | Elliptical closing kernel (bridges filament fragments); `≤1` disables |
| `min_area` | `60` | Drop connected components smaller than this (noise) |
| `refine` | `null` | `null` or `"crf"` (DenseCRF boundary refinement) |

**Top-level training fields**
| Field | Default | Meaning |
|---|---|---|
| `name` | `experiment` | Run directory name under `runs/` |
| `epochs` | `20` | Training epochs |
| `crop_size` | `512` | Training crop size (native resolution) |
| `batch_size` | `6` | Training batch size |
| `accum_steps` | `1` | Gradient-accumulation steps (effective batch = `batch_size × accum_steps`) |
| `steps_per_epoch` | `350` | Optimizer steps per epoch |
| `lr` | `3.0e-4` | Peak learning rate |
| `weight_decay` | `1.0e-4` | AdamW weight decay |
| `warmup_epochs` | `0` | Linear LR warmup epochs (then cosine to 0) |
| `grad_clip_norm` | `0.0` | Gradient clipping norm (`0` = off) |
| `val_frac` | `0.1` | Fraction of observations held out for validation |
| `workers` | `4` | DataLoader worker processes |
| `pos_bias` | `0.85` | Probability a crop is centered on a filament |

### 4.2 Pre-made configs

`configs/` ships ready-to-run configs — pick one, no code edits:

| File | `arch` | `encoder` | `decoder_attention` | run dir |
|------|--------|-----------|---------------------|---------|
| `configs/unet_resnet34.yaml` | `unet` | `resnet34` | — | `runs/unet_r34` |
| `configs/unet_efficientnet-b4.yaml` | `unet` | `efficientnet-b4` | scSE | `runs/unet_effb4` |
| `configs/unetpp.yaml` | `unetpp` | `resnet34` | scSE | `runs/unetpp_r34` |
| `configs/deeplabv3plus.yaml` | `deeplabv3plus` | `resnet34` | — | `runs/dl3p_r34` |
| `configs/fpn.yaml` | `fpn` | `resnet34` | — | `runs/fpn_r34` |
| `configs/pan.yaml` | `pan` | `resnet34` | — | `runs/pan_r34` |
| `configs/example.yaml` | `unet` | `efficientnet-b4` | scSE | `runs/example` (annotated reference) |

---

## 5. Module reference (how to run each)

All scripts are run as modules (`python -m src.<script>`), which keeps the
relative imports working.

### `src/config.py` — configuration
Not run directly. Defines `Config` (dataclass + YAML I/O) and the dataset path
constants. Use it programmatically or via `--config` in the other scripts.

### `src/model.py` — model factory
Not run directly. `ARCHS` maps architecture names to builders; `build_model(cfg)`
constructs the network from a `ModelConfig`. `get_device()` returns the best
available torch device.
```bash
# indirectly, via train:
python -m src.train --arch unetpp --encoder efficientnet-b4 --decoder-attention scse
```

### `src/dataset.py` — data loading & augmentation
Not run directly. Provides COCO loading (`load_coco`), mask rasterization
(`anns_to_mask`), the leak-free file split (`split_by_file`), the cropped
training dataset (`FilamentCropDataset`), the deterministic validation dataset
(`FilamentValDataset`), and the augmentation registry (`AUGS`) composed by
`build_augment(cfg.augment)`.
```bash
# indirectly, via train/evaluate:
python -m src.train --config configs/example.yaml   # augmentation from Config.augment
```

### `src/train.py` — training
Trains the model, builds the loss from `Config.loss`, runs warmup→cosine LR,
optional gradient clipping and accumulation, and checkpoints `best.pt` /
`last.pt` plus the resolved config.
```bash
python -m src.train --config configs/unet_resnet34.yaml
python -m src.train --epochs 80 --lr 2e-4 --focal-weight 1.0   # defaults + overrides
python -m src.train --config configs/example.yaml --resume runs/unet_effb4/last.pt
```
Key flags: `--config`, `--name`, `--arch`, `--encoder`, `--decoder-attention`,
`--epochs`, `--steps-per-epoch`, `--crop-size`, `--batch-size`, `--accum-steps`,
`--lr`, `--weight-decay`, `--warmup-epochs`, `--grad-clip-norm`, `--val-frac`,
`--workers`, `--pos-bias`, `--thr/--min-area/--close-kernel/--tile/--overlap`
(inference/post-proc defaults for the saved config), `--focal-weight`,
`--resume`.

### `src/infer.py` — inference & submission
Runs full-frame prediction (with optional TTA / multi-scale), post-processes
into instances, encodes them as COCO RLE, and writes `submission.csv`.
```bash
python -m src.infer --ckpt runs/unet_r34/best.pt --out submission.csv
python -m src.infer --ckpt runs/dl3p_r34/best.pt --tta true --multi-scale true --refine crf
```
Key flags: `--ckpt`, `--config`, `--images`, `--out`, `--thr`, `--min-area`,
`--close-kernel`, `--tile`, `--overlap`, `--tta`, `--multi-scale`, `--refine`.
If the checkpoint carries a config, inference restores `arch`/encoder and the
saved inference/post-proc settings automatically.

### `src/evaluate.py` — validation diagnostics
Runs inference over the held-out validation observations and reports the Dice
distribution plus one-to-many / many-to-one correspondence counts (fragmentation
and over-merging diagnostics).
```bash
python -m src.evaluate --ckpt runs/unet_r34/best.pt
python -m src.evaluate --ckpt runs/dl3p_r34/best.pt --limit 20 --thr 0.55
```
Key flags: `--ckpt`, `--config`, `--thr`, `--min-area`, `--close-kernel`,
`--val-frac`, `--limit`.

---

## 6. Reproducing a run

```bash
# 1) install deps (see §2)
.venv/bin/pip install -r requirements.txt

# 2) train (checkpoints + resolved config -> runs/<name>/)
python -m src.train --config configs/unet_resnet34.yaml

# 3) validate at full-frame level (Dice + fragmentation diagnostics)
python -m src.evaluate --ckpt runs/unet_r34/best.pt

# 4) generate the submission
python -m src.infer --ckpt runs/unet_r34/best.pt --out submission.csv
```

To compare architectures, train each config, then evaluate each `best.pt`:
```bash
for c in unet_resnet34 unet_efficientnet-b4 unetpp deeplabv3plus fpn pan; do
  python -m src.train --config configs/$c.yaml
  python -m src.evaluate --ckpt runs/${c%_*}_*/best.pt   # see runs/<name>
done
```
(Adjust the run-dir name per config's `name` field; see §4.2.)

---

## 7. Switching models (no code changes)

Because the architecture lives in config, switching is a one-line change:

```bash
# Back to U-Net:
python -m src.train --config configs/unet_resnet34.yaml

# Try DeepLabV3+:
python -m src.train --config configs/deeplabv3plus.yaml

# Or just override on the CLI:
python -m src.train --arch unetpp --encoder efficientnet-b4 --decoder-attention scse
```

`infer` / `evaluate` read the architecture from `runs/<name>/best.pt`
automatically, so you do **not** re-specify the model at inference. Note that
`decoder_attention: scse` is only honoured by `unet` / `unetpp`
(DeepLabV3+ uses its built-in ASPP instead).

---

## 8. Loss, augmentation & post-processing details

**Loss.** Default is Dice (the primary metric) with an optional Focal term to
cope with the extreme foreground/background imbalance, and an optional Tversky
term that down-weights false negatives. They are summed with the configured
weights in `CompositeLoss` (`src/train.py`).

**Augmentation** (`src/dataset.py`, registry `AUGS`):
* `flip_rot` — random 90° rotation + horizontal flip (filaments have no canonical orientation).
* `gamma` — gamma correction to mimic varying exposure.
* `contrast` — brightness/contrast jitter (varying seeing across GONG stations).
* `blur` — slight Gaussian blur.
* `elastic` — elastic deformation for realistic shape variation.
* `coarse_dropout` — randomly drops squares to force context-based segmentation.

Compose any subset via `Config.augment` (list of `{"name": ...}` entries).

**Post-processing** (`src/infer.py`, registry `POSTPROCS`):
* Connected components are computed on a *morphologically closed* copy of the
  binary mask, so nearby fragments of one filament merge into a single instance
  — but each instance keeps only its original (unclosed) mask pixels, so closing
  never adds false-positive area.
* Components under `min_area` are dropped as noise.
* Optional `crf` refinement (`postprocess.refine: crf`) sharpens boundaries
  using the raw image via DenseCRF.

---

## 9. Tips & troubleshooting

* **Out of memory** — lower `crop_size` (e.g. 512), raise `accum_steps`, or
  reduce `batch_size`. DeepLabV3+ / larger encoders use more VRAM than vanilla
  U-Net.
* **CRF import error** — only occurs if `postprocess.refine: crf` is set and
  `pydensecrf` is not installed/built. Either install it or leave `refine: null`.
* **YAML float gotcha** — write learning rates as `3.0e-4`, not `3e-4`
  (PyYAML parses the latter as a string; the loader also coerces defensively).
* **Device** — auto-detected (CUDA → MPS → CPU). Force CPU by editing
  `get_device()` if needed.
* **Reproducibility** — the train/val split is seeded (`split_by_file`, seed 42)
  and by observation file, so validation measures generalization to unseen
  observations.

---

## 10. Submission format

`infer` writes `submission.csv` with columns `filament_id, segmentation_rle`:

* `filament_id` — `<image_stem>_<n>`, e.g. `20150125172714Mh_1`. The suffix is
  only for uniqueness; evaluation matches predictions to ground truth by mask
  overlap, not by index.
* `segmentation_rle` — COCO RLE *counts* (no image size), produced by
  `pycocotools.mask.encode`. All frames are 2048×2048.

---

## 11. Results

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

---

## 12. File layout

```
.
├── README.md                     # this file
├── requirements.txt
├── configs/                      # one ready-to-run config per architecture
│   ├── unet_resnet34.yaml
│   ├── unet_efficientnet-b4.yaml
│   ├── unetpp.yaml
│   ├── deeplabv3plus.yaml
│   ├── fpn.yaml
│   ├── pan.yaml
│   └── example.yaml              # annotated reference
├── src/
│   ├── config.py                 # Config dataclass + YAML + data paths
│   ├── model.py                  # ARCHS registry, build_model, get_device
│   ├── dataset.py                # COCO load, masks, crop datasets, AUGS, build_augment
│   ├── train.py                  # training loop, LOSSES, CompositeLoss, checkpointing
│   ├── infer.py                  # sliding-window/TTA/multi-scale predict, POSTPROCS, RLE
│   └── evaluate.py               # full-frame Dice + fragmentation diagnostics
├── MAGFiLO_1.0_Kaggle_2026/      # dataset (you provide)
└── runs/                         # outputs: runs/<name>/{best.pt,last.pt,config.yaml}
```
