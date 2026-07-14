# Suggested Advancements for Solar Filament Segmentation

A prioritized roadmap of improvements to increase the Dice score beyond the
current baseline (0.662). Organized into three phases by effort and impact.

---

## Baseline (current best: `runs/unet_r34/`)

| Metric | Value |
|--------|-------|
| Architecture | U-Net + ResNet-34 |
| Mean Dice | **0.662** |
| Best epoch val_dice | 0.678 (epoch 19 of 20) |
| Fragmented GT filaments | **66** (dominant failure) |
| Spurious predictions | **531** (largest count) |
| Missed GT filaments | **48** |
| Loss | Dice-only |
| Inference | Single-scale, no TTA |
| Post-processing | threshold=0.6, close_kernel=7, min_area=60 |

**Key insight:** The `configs/unet_resnet34.yaml` already enables Focal loss,
warmup cosine LR, gradient clipping, TTA, and multi-scale -- but the best run
predates those additions and used none of them. Notably, multi-scale with
`scales=[1.0, 0.5]` may actually *harm* performance (see 1.1 caveat), which
may partly explain why those config additions didn't outperform the simpler
baseline.

---

## Phase 1 -- Quick Wins (low effort, high confidence)

### 1.1 Train the Full Config

Run the existing `configs/unet_resnet34.yaml` and `configs/scssnet_resnet34.yaml`
as-is with 80-100 epochs. These already include:

- **Focal loss** (`focal_weight=1.0`) -- penalizes easy negatives, suppressing the
  531 spurious predictions
- **Warmup cosine LR** (`warmup_epochs=5`) -- stable early training
- **Gradient clipping** (`grad_clip_norm=1.0`) -- prevents loss spikes
- **TTA** (`tta=true`, `rot90` + `fliplr`) -- free ~0.01-0.02 Dice
- **Multi-scale inference** (`multi_scale=true`, `scales=[1.0, 0.5]`) -- catches
  filaments at multiple resolutions

  ⚠️ **Caveat:** All images are the same resolution (2048×2048) with a fixed
  solar disk (~1036 px radius). At 0.5× (1024×1024), fine barbs (2-3 px at
  full res) shrink to 1-1.5 px and become invisible. Averaging the 0.5×
  prediction (near-zero on thin structures) with the 1.0× prediction *dilutes*
  confidence on fine details, making fragmentation worse. The model also was
  never trained at 0.5× resolution. If using multi-scale, prefer tighter
  scales like `[0.9, 1.0, 1.1]` — or skip it and invest elsewhere.

**Expected gain:** +0.02-0.04 Dice from Focal + TTA + LR schedule alone;
  multi-scale excluded due to the caveat above.

### 1.2 Add Tversky Loss

Tversky loss generalizes Dice with tunable penalties for FNs vs FPs. The current
config already supports it -- just enable in configs:

```yaml
loss:
  dice_weight: 1.0
  tversky_weight: 1.0
  tversky_alpha: 0.3    # weight on FP
  tversky_beta: 0.7     # weight on FN (higher = penalize missed filaments more)
```

`beta > alpha` penalizes false negatives harder, directly addressing the 48
missed GT filaments and the 66 fragmented instances (where internal low-probability
holes cause the prediction to miss parts of a filament).

**Expected gain:** +0.01-0.02 Dice

### 1.3 CoordConv

**Problem:** Standard convolutions are translation-equivariant, but solar physics
is position-dependent: limb vs. disk center have different foreshortening, noise
levels, and magnetic projection. A ConvNet cannot easily learn "I'm near the
limb, so barbs should be compressed."

**Solution:** Add 2 extra channels to the model input containing normalized
`(x, y)` coordinates in [-1, 1]. Modified `SCSSNet` / `SCSSNetDecoderBlock`
prepends these channels:

```
input (1, H, W) + coord_x (1, H, W) + coord_y (1, H, W) -> (3, H, W)
```

Controlled by `model.use_coordconv: true` in config.

**Implementation:** Add `CoordConv2d` wrapper in `scssnet.py` + new field
`use_coordconv` in `ModelConfig`. ~30 lines total.

**Expected gain:** +0.005-0.015 Dice

### 1.4 Model EMA (Exponential Moving Average)

**Problem:** Training weights oscillate, especially with strong augmentation and
noisy ground-truth (multiple annotators per image). The last checkpoint may not
be the best.

**Solution:** Maintain a separate copy of model weights as an exponential moving
average: `theta_ema <- 0.999 * theta_ema + 0.001 * theta` at each step. Save both regular and
EMA state dicts in checkpoints. Inference loads EMA weights.

```python
# In train.py, after optimizer.step():
ema_model.update_parameters(model)
```

Implementation using `torch.optim.swa_utils.AveragedModel`. ~15 lines.

**Expected gain:** +0.005-0.015 Dice

### 1.5 ConvNeXt / Swin Backbones

**Problem:** ResNet-34 (2015) has limited receptive field and channel design
compared to modern architectures.

**Solution:** smp supports `timm` encoders. Replace `resnet34` with:

| Backbone | Config | Parameters | Key advantage |
|----------|--------|------------|---------------|
| `tu-convnext_tiny` | `encoder: tu-convnext_tiny` | ~28M | Large 7x7 kernels, LayerNorm, GELU |
| `tu-swin_tiny` | `encoder: tu-swin_tiny` | ~28M | Shifted-window self-attention, global context |

No code changes needed -- these are drop-in replacements in the existing
`_base_kwargs()` -> `smp.Unet(encoder_name=...)` path.

**New config files:** `configs/unet_convnext_tiny.yaml`, `configs/scssnet_convnext_tiny.yaml`

**Expected gain:** +0.01-0.03 Dice

### 1.6 Adaptive Thresholding (Otsu per Image)

**Problem:** GONG images from different stations (Bh, Lh, Ch, Th, Uh) have
varying contrast and noise levels. A fixed threshold `thr=0.6` over-segments
low-contrast images and under-segments high-contrast ones.

**Solution:** In `PostProcessor`, when `config.threshold == 'otsu'`:

```python
disk_mask = (distance_from_center < radius)  # same (1024, 1024) center, R~1036
prob_disk = prob[disk_mask]
thr = skimage.filters.threshold_otsu(prob_disk)
```

This computes Otsu's threshold on the model's probability distribution *within
the solar disk only*, adapting to each image individually.

**Implementation:** Modify `PostProcessor.__init__()` / `__call__()` to accept
`'otsu'` as a threshold value. ~20 lines.

**Expected gain:** +0.01-0.02 Dice (especially on low-contrast frames)

---

## Phase 2 -- Training Architecture

### 2.1 Boundary-Aware Loss (Hausdorff Distance)

**Problem:** Dice loss is region-based -- it counts overlapping pixels but does
not penalize boundary misalignment. A 1-pixel displacement of a thin barb
(2-3 px wide) barely changes Dice but is visually and structurally significant.
This is a root cause of fragmentation: the model produces disconnected blobs
instead of a continuous structure because Dice does not enforce connectivity.

**Solution:** Add a differentiable Hausdorff distance (HD) loss term:

```python
class HausdorffBoundaryLoss(nn.Module):
    def forward(self, logits, target):
        prob = torch.sigmoid(logits)
        # Distance transform of GT boundary
        gt_dist = distance_transform(~target.bool())  # 0 at boundary, increasing inward/outward
        # HD-like term: penalize high probability far from GT boundary
        boundary_penalty = (prob * gt_dist).mean()
        # ... also penalize low probability near GT boundary
        return boundary_penalty
```

Monai provides `monai.losses.HausdorffDTLoss` -- can use directly.

Add to `LossConfig`: `boundary_weight: float = 0.1`

**Expected gain:** +0.02-0.04 Dice (addresses fragmentation + barb preservation)

### 2.2 Deep Supervision

**Problem:** Gradients must propagate through 4-5 decoder levels. Early decoder
blocks receive weak supervision for fine-scale features (barbs).

**Solution:** Attach auxiliary `Conv2d(1x1)` segmentation heads after each
decoder block. During training, the loss is a weighted sum of main + auxiliary
losses:

```
total_loss = main_loss + 0.3 * aux_loss_3 + 0.2 * aux_loss_2 + 0.1 * aux_loss_1
```

Each auxiliary head predicts at its native resolution; GT is downsampled
(`F.interpolate(mask, scale_factor=2^i, mode='nearest')`) to match.

Implementation changes:
- `SCSSNet.forward()` returns `[pred, aux_3, aux_2, aux_1]` during training
- `train.py` computes auxiliary Dice losses against downsampled GT

**Expected gain:** +0.01-0.02 Dice

### 2.3 Full-Frame Fine-Tune

**Problem:** Training on random 512x512 crops means the model never sees the
full 2048x2048 context. At inference, the sliding-window pattern (Hann blending)
creates a distribution shift -- tile boundaries are smoothed in a way never seen
during training.

**Solution:** Two-stage training:

1. **Stage 1 (crop-based):** Standard `FilamentCropDataset`, 80 epochs
2. **Stage 2 (full-frame):** Switch to `FilamentFullFrameDataset` that loads
   full 2048x2048 images. Train for 5-10 epochs with:
   - Batch size = 1 (full frame)
   - LR = 1e-5 (10x lower)
   - No augmentation (or minimal)
   - Gradient checkpointing if GPU memory is tight

Implementation: Add `FilamentFullFrameDataset` in `dataset.py`, add
`--full-frame-epochs 5` CLI flag.

**Expected gain:** +0.01-0.02 Dice

---

## Phase 3 -- Advanced

### 3.1 Polar Transform

**Problem:** Filaments near the limb are foreshortened -- their apparent width
decreases due to projection effects. Standard CNNs operate in Cartesian space
where a barb at disk center (wide) and the same barb at the limb (narrow) look
completely different, forcing the model to learn two representations.

**Solution:** Transform the image from Cartesian (x, y) to polar (r, theta) centered
on the solar disk:

```
I_cart(2048x2048) -> I_polar(R x Theta) ~ I_polar(1036 x ~2048)
```

- Rows = radial distance from disk center (0 -> R)
- Columns = angular position (0 -> 2pi)
- The solar limb maps to the top row; disk center to the bottom

**Benefits:**
- Foreshortening is normalized -- a barb has the same width regardless of radius
- Convolutions in polar space are rotation-equivariant along the theta axis
- Off-disk region maps to a clean rectangular boundary
- Filament spines aligned along neutral lines appear as smooth curves in polar space

**Implementation:**

```python
# src/polar.py
class PolarMapper:
    def __init__(self, cx=1024, cy=1024, radius=1036, r_res=1024, theta_res=2048):
        # Precompute polar grid
        theta, r = np.meshgrid(np.linspace(0, 2*np.pi, theta_res),
                               np.linspace(0, radius, r_res))
        x = cx + r * np.cos(theta)
        y = cy + r * np.sin(theta)
        self.map_x, self.map_y = x.astype(np.float32), y.astype(np.float32)

    def cart_to_polar(self, img):
        return cv2.remap(img, self.map_x, self.map_y, cv2.INTER_LINEAR)

    def polar_to_cart(self, img_polar, out_shape=(2048, 2048)):
        # Inverse mapping
        ...
```

- `PolarCropDataset`: wraps `FilamentCropDataset` but applies polar transform
  before cropping
- `PolarInference`: runs sliding window in polar space, inverts back to
  Cartesian for post-processing

**Expected gain:** +0.02-0.05 Dice (biggest potential single improvement)

### 3.2 Multi-Model Ensemble

**Problem:** Different architectures make different errors -- U-Net captures
global shape well, DeepLabV3+ handles boundaries, SCSS-Net is lighter.

**Solution:** Average probability maps from multiple models before
post-processing:

```python
class EnsemblePredictor:
    def __init__(self, predictors: list):
        self.predictors = predictors

    def __call__(self, img_u8):
        probs = [p(img_u8) for p in self.predictors]
        return np.mean(probs, axis=0)  # average before thresholding
```

Config-driven:

```yaml
inference:
  ensemble:
    - runs/unet_r34/best.pt
    - runs/scssnet_r34/best.pt
    - runs/dl3p_r34/best.pt
```

Each model runs independently; averaging happens on the probability map, so
post-processing (connected components, CRF) works on the fused prediction.

**Expected gain:** +0.02-0.04 Dice (diminishing returns after 3-4 models)

---

## Dependency Graph

```
Phase 1 (parallel, no deps):
  |-- 1.1 Train full config + longer        -- standalone
  |-- 1.2 Tversky loss                      -- standalone
  |-- 1.3 CoordConv                         -- model change
  |-- 1.4 Model EMA                         -- training loop change
  |-- 1.5 ConvNeXt / Swin configs           -- standalone
  |-- 1.6 Adaptive thresholding             -- inference change

Phase 2 (depends on Phase 1):
  |-- 2.1 Boundary loss                     -- build on altered train loop
  |-- 2.2 Deep supervision                  -- modify model + train loop
  |-- 2.3 Full-frame fine-tune              -- modify dataset + train loop

Phase 3 (depends on Phase 2):
  |-- 3.1 Polar transform                   -- new dataset, model agnostic
  |-- 3.2 Ensemble                          -- needs trained multi-models
```

---

## Effort Summary

| Item | Files | Lines | Risk | Blocks |
|------|-------|-------|------|--------|
| 1.1 Full config train | -- | 0 | None | -- |
| 1.2 Tversky loss | configs | 0 | None | -- |
| 1.3 CoordConv | scssnet.py, config.py, model.py | ~40 | Low | -- |
| 1.4 Model EMA | train.py | ~25 | Low | -- |
| 1.5 ConvNeXt configs | configs/*.yaml | ~20 | None | -- |
| 1.6 Adaptive threshold | infer.py, evaluate.py | ~25 | Low | -- |
| **Phase 1 total** | **6-7 files** | **~110** | | |
| 2.1 Boundary loss | train.py, config.py | ~60 | Medium | -- |
| 2.2 Deep supervision | scssnet.py, train.py | ~70 | Medium | 1.3 |
| 2.3 Full-frame fine-tune | dataset.py, train.py | ~80 | Medium | 1.1 |
| **Phase 2 total** | **4 files** | **~210** | | |
| 3.1 Polar transform | polar.py, dataset.py, infer.py | ~200 | High | 2.3 |
| 3.2 Ensemble | infer.py | ~50 | Low | 1.1, 1.5 |
| **Phase 3 total** | **3 files** | **~250** | | |

---

## Current Config YAML (add to each config)

```yaml
# New fields to add to configs after implementation
model:
  use_coordconv: true     # Phase 1.3

loss:
  tversky_weight: 1.0     # Phase 1.2
  tversky_alpha: 0.3
  tversky_beta: 0.7
  boundary_weight: 0.1    # Phase 2.1
  deep_supervision: true   # Phase 2.2

inference:
  threshold: otsu          # Phase 1.6
  # multi_scale: true      # ⚠️ Avoid with scales=[1.0, 0.5]. Use [0.9, 1.0, 1.1] if at all, or skip.
  # scales: [0.9, 1.0, 1.1]
  ensemble: []             # Phase 3.2

epochs: 100                # Phase 1.1
full_frame_epochs: 5       # Phase 2.3
```

---

## Expected Total Dice Gain

| Phase | Min | Max | Cumulative (min) | Cumulative (max) |
|-------|-----|-----|-------------------|-------------------|
| Baseline | -- | -- | 0.662 | 0.662 |
| Phase 1 | +0.06 | +0.15 | **0.722** | **0.812** |
| Phase 2 | +0.04 | +0.08 | **0.762** | **0.892** |
| Phase 3 | +0.04 | +0.09 | **0.802** | **0.982** |

*Realistic target after all phases: **~0.78-0.85 Dice** (competitive for the
leaderboard). Gains are not perfectly additive -- some overlap between techniques.*
