# Planned Refactoring: Modular Architecture for Accuracy Improvements

## Goal

Make every major component (model, loss, augmentation, post-processing, training hyperparameters) **config-driven and swappable** without touching source code. Then layer accuracy improvements on top.

---

## Current Architecture (monolithic)

```
src/
  model.py      # build_model(arch, encoder) — 2 hardcoded archs, no attention
  dataset.py    # _augment() hardcoded inside FilamentCropDataset
  train.py      # argparse for every param, Dice+BCE loss hardcoded, 20 epochs, 512 crops
  infer.py      # sliding window + extract_instances() hardcoded, no TTA
  evaluate.py   # imports from train/infer, hardcoded metrics
```

**Problem:** Changing from ResNet34 → EfficientNet-B4 requires code edits. Changing loss requires code edits. Adding TTA requires code edits. Experiments are slow to iterate.

---

## Proposed Architecture (modular)

### New File Layout

```
src/
  __init__.py
  config.py          # Central Config dataclass (+ YAML serialization)
  registry.py        # Decorator-based registries: MODELS, LOSSES, AUGS, POSTPROCS
  model.py           # Model builders (one function per arch, @register_model)
  loss.py            # Loss builders (@register_loss)
  augment.py         # Augmentation transforms (@register_aug)
  postprocess.py     # Post-processing strategies (@register_postproc)
  dataset.py         # FilamentCropDataset takes external augment_fn
  train.py           # Reads Config, orchestrates training loop
  infer.py           # Reads Config, orchestrates inference pipeline
  evaluate.py        # Reads Config, orchestrates evaluation
  utils.py           # device detection, normalization, RLE encoding
configs/
  unet_resnet34.yaml
  unet_effnetb4.yaml
  unetpp_convnext.yaml
  deeplabv3plus_effnet.yaml
```

---

### 1. `config.py` — Central Configuration

```python
@dataclass
class Config:
    # Metadata
    name: str = "experiment"

    # Model — change arch/encoder here
    model: ModelConfig = field(default_factory=lambda: ModelConfig(
        arch="unet",           # unet | unetpp | deeplabv3plus | fpn | ...
        encoder="resnet34",    # resnet34 | efficientnet-b4 | tu-convnext_tiny | ...
        encoder_weights="imagenet",
        decoder_attention=None,  # None | "scse"
        in_channels=1,
        out_channels=1,
    ))

    # Loss — swap by name
    loss: LossConfig = field(default_factory=lambda: LossConfig(
        dice_weight=1.0,
        focal_weight=1.0,
        focal_alpha=0.25,
        focal_gamma=2.0,
    ))

    # Training
    epochs: int = 50
    crop_size: int = 1024
    batch_size: int = 4
    accum_steps: int = 2           # gradient accumulation
    steps_per_epoch: int = 500
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    grad_clip_norm: float = 1.0
    val_frac: float = 0.1
    workers: int = 4
    pos_bias: float = 0.85

    # Augmentation — list of named transforms with params
    augment: list = field(default_factory=lambda: [
        {"name": "flip_rot"},
        {"name": "gamma", "prob": 0.7, "range": [0.8, 1.25]},
        {"name": "contrast", "prob": 0.7, "alpha": [0.85, 1.15], "beta": [-15, 15]},
        {"name": "blur", "prob": 0.3, "ksize": 3, "sigma": [0.3, 1.0]},
        {"name": "elastic", "prob": 0.3},
        {"name": "coarse_dropout", "prob": 0.2},
    ])

    # Inference
    inference: InferenceConfig = field(default_factory=lambda: InferenceConfig(
        tile=512,
        overlap=256,
        tta=True,               # test-time augmentation
        tta_transforms=["rot90", "fliplr"],
        multi_scale=True,
        scales=[1.0, 0.5],
        batch_size=8,
    ))

    # Post-processing
    postprocess: PostProcessConfig = field(default_factory=lambda: PostProcessConfig(
        threshold=0.5,
        close_kernel=7,
        min_area=60,
        refine=None,            # None | "crf" | "grabcut"
    ))

    @classmethod
    def from_yaml(cls, path): ...
    def to_yaml(self, path): ...
    def save(self, run_dir): ...
```

**Switching models is a one-line YAML edit:**

```yaml
# configs/unet_effnetb4.yaml
model:
  arch: unet
  encoder: efficientnet-b4
  decoder_attention: scse
```

---

### 2. `registry.py` — Decorator-Based Registry

```python
MODELS = {}
LOSSES = {}
AUGMENTATIONS = {}
POSTPROCESSORS = {}

def _make_register(registry):
    def register(name):
        def decorator(fn):
            registry[name] = fn
            return fn
        return decorator
    return register

register_model = _make_register(MODELS)
register_loss = _make_register(LOSSES)
register_aug = _make_register(AUGMENTATIONS)
register_postproc = _make_register(POSTPROCESSORS)
```

**Adding a new component = one function + one decorator.** No other file touched.

---

### 3. `model.py` — Registry-Driven Builders

#### Current code (hardcoded dict lookup):

```python
def build_model(arch="unet", encoder="resnet34", in_channels=1):
    cls = {"unet": smp.Unet, "unetpp": smp.UnetPlusPlus}[arch]
    return cls(encoder_name=encoder, encoder_weights="imagenet",
               in_channels=in_channels, classes=1, activation=None)
```

#### Proposed (registry, extensible, supports attention):

```python
@register_model("unet")
def build_unet(cfg: ModelConfig) -> nn.Module:
    return smp.Unet(
        encoder_name=cfg.encoder,
        encoder_weights=cfg.encoder_weights,
        in_channels=cfg.in_channels,
        classes=cfg.out_channels,
        activation=None,
        decoder_attention_type=cfg.decoder_attention,
    )

@register_model("unetpp")
def build_unetpp(cfg: ModelConfig) -> nn.Module:
    return smp.UnetPlusPlus(
        encoder_name=cfg.encoder,
        encoder_weights=cfg.encoder_weights,
        in_channels=cfg.in_channels,
        classes=cfg.out_channels,
        activation=None,
        decoder_attention_type=cfg.decoder_attention,
    )

@register_model("deeplabv3plus")
def build_deeplabv3plus(cfg: ModelConfig) -> nn.Module:
    return smp.DeepLabV3Plus(
        encoder_name=cfg.encoder,
        encoder_weights=cfg.encoder_weights,
        in_channels=cfg.in_channels,
        classes=cfg.out_channels,
        activation=None,
    )

def build_model(cfg: ModelConfig) -> nn.Module:
    return MODELS[cfg.arch](cfg)
```

**To add a new architecture (e.g. FPN, PAN, PSPNet):**

```python
@register_model("fpn")
def build_fpn(cfg: ModelConfig) -> nn.Module:
    return smp.FPN(
        encoder_name=cfg.encoder,
        encoder_weights=cfg.encoder_weights,
        in_channels=cfg.in_channels,
        classes=cfg.out_channels,
    )
```

No changes to train.py, infer.py, or evaluate.py.

---

### 4. `loss.py` — Composable Loss Factory

#### Current (hardcoded in train.py):

```python
dice_loss = smp.losses.DiceLoss(mode="binary")
bce_loss = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(3.0, device=device))
loss = dice_loss(logits, y) + 0.5 * bce_loss(logits, y)
```

#### Proposed:

```python
@register_loss("dice")
def dice_loss(**kw):
    return smp.losses.DiceLoss(mode="binary", **kw)

@register_loss("focal")
def focal_loss(alpha=0.25, gamma=2.0, **kw):
    return smp.losses.FocalLoss(mode="binary", alpha=alpha, gamma=gamma, **kw)

@register_loss("tversky")
def tversky_loss(alpha=0.3, beta=0.7, **kw):
    return smp.losses.TverskyLoss(mode="binary", alpha=alpha, beta=beta, **kw)

class CompositeLoss(nn.Module):
    """Weighted sum of multiple losses."""
    def __init__(self, losses_and_weights: list):
        super().__init__()
        self.losses = nn.ModuleList([l for l, w in losses_and_weights])
        self.weights = [w for l, w in losses_and_weights]

    def forward(self, logits, target):
        return sum(w * l(logits, target) for l, w in zip(self.losses, self.weights))

def build_loss(cfg: LossConfig) -> nn.Module:
    components = [
        (LOSSES["dice"](), cfg.dice_weight),
        (LOSSES["focal"](alpha=cfg.focal_alpha, gamma=cfg.focal_gamma), cfg.focal_weight),
    ]
    return CompositeLoss(components)
```

---

### 5. `augment.py` — Composable Augmentation Pipeline

#### Current (hardcoded inside FilamentCropDataset._augment):

```python
@staticmethod
def _augment(img, mask, rng):
    # flip, rot, gamma, contrast, blur — all in one method
```

#### Proposed:

```python
@register_aug("flip_rot")
def flip_rot(img, mask, rng, **kw):
    k = rng.randint(4)
    if k:
        img, mask = np.rot90(img, k).copy(), np.rot90(mask, k).copy()
    if rng.rand() < 0.5:
        img, mask = np.fliplr(img).copy(), np.fliplr(mask).copy()
    return img, mask

@register_aug("gamma")
def gamma_correct(img, mask, rng, prob=0.7, range=(0.8, 1.25)):
    if rng.rand() < prob:
        g = rng.uniform(*range)
        lut = ((np.arange(256) / 255.0) ** g * 255).astype(np.uint8)
        img = lut[img]
    return img, mask

@register_aug("elastic")
def elastic_deform(img, mask, rng, prob=0.3, alpha=60, sigma=8):
    if rng.rand() < prob:
        # elastic deformation using cv2 remap
        ...
    return img, mask

@register_aug("coarse_dropout")
def coarse_dropout(img, mask, rng, prob=0.2, hole_size=32, fill=0):
    if rng.rand() < prob:
        # randomly drop square regions (forces context-based segmentation)
        ...
    return img, mask

def build_augment_pipeline(config_list, seed=None):
    rng = np.random.RandomState(seed) if seed else np.random
    transforms = []
    for entry in config_list:
        name = entry.pop("name")
        transforms.append((AUGMENTATIONS[name], entry))

    def pipeline(img, mask):
        for fn, params in transforms:
            img, mask = fn(img, mask, rng=rng, **params)
        return img, mask

    return pipeline
```

`FilamentCropDataset` takes `augment_fn` as an external callable instead of having `_augment` hardcoded.

---

### 6. `postprocess.py` — Pluggable Post-Processing

#### Current (hardcoded in extract_instances):

```python
def extract_instances(prob, thr=0.5, min_area=60, close_kernel=7):
    binary = (prob > thr).astype(np.uint8)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    # connected components ...
```

#### Proposed:

```python
@register_postproc("connected_components")
def connected_components(prob, config, **kw):
    binary = (prob > config.threshold).astype(np.uint8)
    if config.close_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.close_kernel, config.close_kernel))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    n, labels = cv2.connectedComponents(binary, connectivity=8)
    instances = []
    for lbl in range(1, n):
        inst = (labels == lbl).astype(np.uint8)
        if inst.sum() >= config.min_area:
            instances.append(inst)
    return instances

@register_postproc("crf")
def crf_refine(prob, img_u8, config, **kw):
    from pydensecrf import densecrf
    # DenseCRF post-processing on probability map using image pixels
    # returns refined probability or directly instances
    ...

def build_postprocessor(config):
    steps = []
    if config.refine == "crf":
        steps.append(POSTPROCESSORS["crf"])
    steps.append(POSTPROCESSORS["connected_components"])
    return PostProcessor(steps, config)
```

---

### 7. `infer.py` — TTA + Multi-Scale Predictor

#### Current (no TTA, single-scale):

```python
prob = predict_full(model, img, device, tile=512, overlap=256)
```

#### Proposed:

```python
@register_tta("rot90")
def tta_rot90(x, k=1):
    return np.rot90(x, k)

@register_tta("fliplr")
def tta_fliplr(x):
    return np.fliplr(x)

class TTAWrapper:
    def __init__(self, model, transforms, device):
        self.model = model
        self.transforms = transforms
        self.device = device

    @torch.no_grad()
    def __call__(self, img_u8):
        probs = []
        for t in self.transforms:
            transformed = t.apply(img_u8)       # forward transform
            prob = sliding_window(self.model, transformed, ...)
            prob = t.inverse(prob)              # inverse transform
            probs.append(prob)
        return np.mean(probs, axis=0)

class MultiScalePredictor:
    def __init__(self, predictor, scales=[1.0, 0.5]):
        self.predictor = predictor
        self.scales = scales

    @torch.no_grad()
    def __call__(self, img_u8):
        probs = []
        for s in self.scales:
            if s != 1.0:
                h, w = img_u8.shape
                scaled = cv2.resize(img_u8, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
                prob = self.predictor(scaled)
                prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                prob = self.predictor(img_u8)
            probs.append(prob)
        return np.mean(probs, axis=0)
```

---

## Accuracy Improvements (Layer 2)

After the modular refactoring, these improvements become one-config-line changes:

| Improvement | Mechanism | Config Change |
|---|---|---|
| **Focal Loss** | Replaces BCE for class imbalance | `loss.focal_weight: 1.0` |
| **EfficientNet-B4** | Better backbone | `model.encoder: efficientnet-b4` |
| **scSE attention** | Squeeze-and-excitation in decoder | `model.decoder_attention: scse` |
| **1024 crops** | Larger context | `crop_size: 1024`, `accum_steps: 2` |
| **50+ epochs** | Longer training | `epochs: 50` |
| **Warmup cosine LR** | Stable early training | `warmup_epochs: 5` |
| **Gradient clipping** | Prevents explosion | `grad_clip_norm: 1.0` |
| **Elastic deformation** | More realistic augment | Add `elastic` to augment list |
| **Coarse dropout** | Robust to missing context | Add `coarse_dropout` to augment list |
| **TTA** | Free Dice boost | `inference.tta: true` |
| **Multi-scale** | Catches fine + coarse features | `inference.multi_scale: true` |
| **CRF refinement** | Sharper boundaries | `postprocess.refine: crf` |
| **Ensemble** | Average 3 models | Config-driven ensemble loader |
| **Full-frame fine-tune** | Final polish | Second training phase with no crops |

---

## Usage After Refactoring

```bash
# Train a new model
python -m src.train configs/unet_effnetb4.yaml

# Train a different architecture
python -m src.train configs/deeplabv3plus_effnet.yaml

# Override any param on the CLI
python -m src.train configs/unet_effnetb4.yaml --epochs 80 --lr 2e-4

# Run inference
python -m src.infer configs/unet_effnetb4.yaml --ckpt runs/unet_effnetb4/best.pt

# Evaluate
python -m src.evaluate configs/unet_effnetb4.yaml --ckpt runs/unet_effnetb4/best.pt
```

---

## What Stays the Same

- `dataset.py` — No changes to `anns_to_mask`, `split_by_file`, `read_gray`, `normalize`, `load_coco`
- `utils.py` — `get_device()` moves here, new file
- `IMG_SIZE`, `NORM_MEAN`, `NORM_STD` — constants stay in `dataset.py`

## What Gets Deleted

- `model.py` old `build_model()` — replaced by registry version
- `train.py` old argparse — replaced by Config + dataclass-based CLI overrides

## What Gets Refactored

- `train.py` — reads from Config, uses registry, adds warmup + grad clipping
- `infer.py` — uses Config for all params, adds TTA/multi-scale wrappers
- `evaluate.py` — reads from Config, uses registry for postproc
- `dataset.py` — `FilamentCropDataset` takes `augment_fn` as callable, `_augment` moves to `augment.py`
