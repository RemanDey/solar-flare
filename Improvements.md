# Improvements.md — What Got Us to 0.68, and What to Do Next

## Part 1 — Analysis of the pulled changes (0.662 → 0.68 LB)

The pull brought in ~12k lines across 8 commits (`5896678` … `30166db`). The old
repo was a single hardcoded U-Net/ResNet-34 pipeline; the new code is a fully
config-driven multi-architecture framework. The concrete changes that moved the
score:

### 1. Loss upgrade: Dice + Focal + Tversky (`src/train.py`)
- A loss registry now combines weighted **Dice + Focal + Tversky**.
- Tversky is configured with `alpha=0.3, beta=0.7` — false negatives are
  penalized ~2.3× harder than false positives. This directly attacks the two
  dominant failure modes measured on validation: **fragmented filaments (66)**
  and **missed filaments (48)**. Fewer FNs = fewer broken/missing instances =
  higher per-filament Dice.

### 2. Fixed multi-scale inference (`configs/*`, `src/infer.py`)
- Old: `scales: [1.0, 0.5]` — at 0.5× resolution, 2–3 px barbs vanish, so the
  averaged probability map was *diluted* on fine structures.
- New: `scales: [0.9, 1.0, 1.1]` plus a proper **TTA registry**
  (rot90/rot180/fliplr/flipud with exact inverses). This recovers thin-structure
  confidence instead of destroying it.

### 3. Adaptive Otsu thresholding (`src/infer.py`)
- GONG stations (Bh/Lh/Ch/Th/Uh/Mh) have different contrast/noise. A fixed
  `thr=0.6` over-segments low-contrast frames and under-segments high-contrast
  ones. `--thr otsu` now computes a per-image threshold on the probability
  distribution **inside the solar disk only**.

### 4. Two-stage training with full-frame fine-tune (`src/dataset.py`, `src/train.py`)
- Stage 1: filament-biased 512×512 crops (as before).
- Stage 2 (`--full-frame-epochs`, LR 10× lower): fine-tune on whole 2048×2048
  frames, so the model sees the exact statistics it is evaluated on and
  tile-boundary discontinuities (a direct cause of fragmentation) shrink.

### 5. Multi-architecture model factory (`src/model.py`, `src/scssnet.py`, `configs/`)
- `build_model()` now serves **unet, unetpp, deeplabv3plus, fpn, pan, scssnet**
  with any smp encoder and optional `scse` decoder attention.
- Run dirs (`runs/dl3p_r34`, `runs/unetpp_r34`, `runs/pan_r34`,
  `runs/scssnet_r34`) + `kaggle_training.ipynb` show the team trained several
  variants on Kaggle GPUs and picked the best (submissions 2/3/5 = the 8 LB
  submissions that landed at **0.68**).

### 6. CropUNet instance refiner (`src/refiner.py`) — built but optional
- Two-stage detect→refine: each coarse instance is cropped with 1.8× context
  to 256×256 and re-segmented by a ResNet-18 CropUNet, then overlapping
  instances are merged via an IoU adjacency graph (`merge_overlaps`).
- This is the biggest *untapped* lever (est. +0.03–0.06) — see below.

### Net effect
Better FN-weighted loss + non-destructive multi-scale TTA + per-image
thresholds + full-frame fine-tuning ≈ **+0.018 Dice** (0.662 → 0.68), mostly by
reducing fragmentation and missed small filaments rather than by changing the
base architecture.

---

## Part 2 — Suggested next improvements (ranked by expected ROI)

### A. Train and enable the CropUNet refiner (highest ROI, code already exists)
The refiner is implemented but no `runs/refiner/` checkpoint exists yet.
```bash
python -m src.train --train-refiner --refiner-epochs 8 --refiner-out runs/refiner
python -m src.infer --ckpt runs/<best>/best.pt --refine crop_unet
```
Expected: **+0.03–0.06** — it re-segments each instance at native resolution,
recovering barbs and healing fragmentation. Sweep `refine_threshold`
(0.45–0.6) and `merge_iou_threshold` (0.25–0.45) on validation.

### B. Use the spine annotations as auxiliary supervision (untapped data)
Every annotation ships a **spine polyline** that nobody is using. Add a second
decoder head predicting a rasterized (dilated) spine mask with its own Dice
loss. This teaches the model filament *connectivity*, directly fighting
fragmentation — the thing the competition explicitly penalizes (one-to-many
relations). Cheap to add: rasterize spines in `FilamentCropDataset`, weight
the auxiliary loss ~0.3.

### C. Ensemble the architectures you already trained
You have checkpoints/configs for unet, unetpp, deeplabv3plus, pan, scssnet.
Average their probability maps *before* thresholding (the infer pipeline is
already probability-based, so this is ~20 lines):
```
prob = mean(prob_unetpp, prob_dl3p, prob_unet_effb4)
```
Diverse decoders (U-Net skip-connections vs. ASPP) make complementary errors.
Expected: **+0.01–0.02**, very low risk. Mind the efficiency criterion —
2–3 models max, fp16 inference.

### D. Handle multi-annotator labels as soft targets
The same image appears under several annotator batches and is currently
treated as independent samples — meaning the model gets *contradictory*
hard labels for identical pixels. Instead, group annotations per image and
train on the **mean mask** (soft label in [0,1]) or annotator-averaged Dice.
This calibrates probabilities near ambiguous boundaries, which also makes
Otsu thresholding more stable. Expected: **+0.01**.

### E. Fragment stitching along filament orientation (post-processing, no retrain)
After connected components, fit an orientation (PCA of pixel coords / predicted
spine) per instance and **merge components whose endpoints are within N px and
roughly collinear**. Plain morphological closing (current `close=7`) is
isotropic and can't bridge 20–40 px gaps without fattening the mask;
orientation-aware linking can. Directly reduces the one-to-many penalty.

### F. Longer training + EMA of weights
`runs/dl3p_r34_train.log` shows val Dice still climbing at the last logged
epoch. Train 80–100 epochs (configs default to 50) and keep an **exponential
moving average** of weights for evaluation (~15 lines in the train loop).
Expected: **+0.01–0.03** combined.

### G. Stronger encoder at higher crop resolution
`configs/unet_efficientnet-b4.yaml` and `scssnet_efficientnet-b4.yaml` exist
but no effb4 run dir does. EfficientNet-B4 or `tu-convnext_tiny` at 640–768
crops sees more context per tile at the same native resolution. Expected:
**+0.01–0.02** over ResNet-34.

### H. Per-station threshold calibration (quick, no retrain)
The filename encodes the observatory (`Bh`, `Lh`, `Ch`, `Th`, `Uh`, `Mh`).
Sweep the optimal threshold per station on validation and use a lookup at
inference (fall back to Otsu for unseen stations). Complements Otsu with a
prior; essentially free.

### I. Preprocessing: limb-darkening flattening + CLAHE
H-alpha disks are brighter at center than the limb, so "dark = filament" means
different intensities at different disk radii. Divide out a fitted radial
brightness profile (or apply CLAHE inside the disk) before normalization.
Makes limb filaments — a classic miss — look like disk-center filaments.

### Suggested order of execution
| Step | Effort | Retrain? | Expected gain |
|------|--------|----------|---------------|
| A. Train + enable refiner | low (code exists) | refiner only | +0.03–0.06 |
| C. 2–3 model ensemble | low | no | +0.01–0.02 |
| H. Per-station thresholds | trivial | no | +0.005–0.01 |
| E. Orientation-aware stitching | medium | no | +0.005–0.015 |
| F. 80–100 epochs + EMA | low | yes | +0.01–0.03 |
| B. Spine auxiliary head | medium | yes | +0.01–0.02 |
| D. Soft multi-annotator labels | medium | yes | +0.01 |
| G. EfficientNet-B4 / ConvNeXt | low | yes | +0.01–0.02 |
| I. Limb-darkening correction | medium | yes | +0.005–0.01 |

Realistic target after A+C+F+E: **~0.72–0.74** mean Dice. Remember the final
score is only 70% quantitative — keep the README pipeline description and code
modularity current (the new config-driven layout scores well on the 30%
qualitative rubric; document the refiner once it's trained).
