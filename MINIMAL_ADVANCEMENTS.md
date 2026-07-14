# Minimal Advancements for Solar Filament Segmentation

A distilled, executable plan focused on the highest-ROI changes to push beyond
the current baseline Dice of **0.662**. Every item here is backed by code
changes already made in the repo; enable them and re-train.

---

## 1. Enable Tversky Loss  (config only)

The Tversky loss generalizes Dice with separate weights for false positives
(`alpha`) and false negatives (`beta`). Setting `beta > alpha` directly penalizes
the dominant failure modes: **66 fragmented GT filaments** and **48 missed filaments**.

| Config key | Recommended | Effect |
|------------|-------------|--------|
| `tversky_weight` | `1.0` | Activate |
| `tversky_alpha` | `0.3` | Weak FP penalty |
| `tversky_beta` | `0.7` | Strong FN penalty (fix fragmentation) |

**Already done:** All configs have `tversky_weight: 1.0` and `scales: [0.9, 1.0, 1.1]` applied.

Expected gain: **+0.01–0.02 Dice** (additive with Focal loss for spurious predictions)

---

## 2. Fix Multi-Scale Scales  (config only)

`scales: [1.0, 0.5]` is actively harmful for this dataset because at 0.5x
resolution, thin filament barbs (2–3 px) become invisible. Averaging in the
near-zero 0.5x prediction dilutes confidence on fine structures, worsening
fragmentation.

| Before | After |
|--------|-------|
| `scales: [1.0, 0.5]` | `scales: [0.9, 1.0, 1.1]` |

Expected gain: Prevents **–0.01 to –0.02 Dice regression**.

---

## 3. Adaptive Otsu Thresholding  (~20 lines, inference only, no retrain)

**Problem:** GONG stations (Bh, Lh, Ch, Th, Uh) produce different contrast/noise
levels. A fixed threshold over-segments low-contrast images and under-segments
high-contrast ones.

**Solution:** Compute Otsu's threshold on the model's probability distribution
*within the solar disk only*, adapting per image.

**Status:** Implemented in `src/infer.py`. Enable by setting
`postprocess.threshold: 'otsu'` in config, or pass `--thr otsu` to `infer.py`.

Expected gain: **+0.01–0.02 Dice** (especially on low-contrast frames)

---

## 4. Full-Frame Fine-Tune  (~80 lines, two-stage training)

**Problem:** The model is trained on 512×512 crops but evaluated via sliding
window on full 2048×2048 images. Tile-boundary artifacts create artificial
discontinuities, directly causing fragmentation.

**Solution:** Two-stage training:

1. **Stage 1 (crop-based):** Existing `FilamentCropDataset`, 80+ epochs
2. **Stage 2 (full-frame):** `FilamentFullFrameDataset` loads entire 2048×2048
   images. Train 5–10 epochs with:
   - Batch size = 1 (full frame)
   - LR = 1e–5 (10× lower than Stage 1)
   - No augmentation

**Status:** `FilamentFullFrameDataset` added in `src/dataset.py`.
CLI flags `--full-frame-epochs` and `--full-frame-lr` added to `train.py`.
Config fields `full_frame_epochs` and `full_frame_lr` in `src/config.py`.

Expected gain: **+0.01–0.02 Dice** (directly addresses fragmentation)

---

## Summary of Required Config Changes

```yaml
# All configs updated with:
loss:
  dice_weight: 1.0
  focal_weight: 1.0
  tversky_weight: 1.0        # ← was 0.0
  tversky_alpha: 0.3
  tversky_beta: 0.7

inference:
  scales: [0.9, 1.0, 1.1]   # ← was [1.0, 0.5]
  # threshold: otsu           # uncomment for adaptive thresholding (no retrain needed)

# For full-frame fine-tune, add to any config (optional):
# full_frame_epochs: 5
# full_frame_lr: 1e-5
```

---

## Expected Cumulative Gain

| Advancement | Dice Gain | Cumulative |
|-------------|-----------|------------|
| Baseline | — | 0.662 |
| + Tversky loss | +0.01–0.02 | ~0.672–0.682 |
| + Otsu thresholding | +0.01–0.02 | ~0.682–0.702 |
| + Full-frame fine-tune | +0.01–0.02 | ~0.692–0.722 |
| + Train 80–100 epochs | +0.02–0.04 | ~0.712–0.762 |

All four improvements are additive (they address different failure modes) and
require no architectural changes — just config tweaks and one extra training
stage.
