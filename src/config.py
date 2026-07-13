"""Central configuration for the filament segmentation pipeline.

Everything that used to be a hardcoded constant or argparse flag now lives in a
single :class:`Config` dataclass. A run is fully described by one Config object,
which can be created with defaults, loaded from / saved to YAML, and overridden
via CLI flags. Keeping the config in one place is what makes the model, loss,
augmentation, post-processing and training hyperparameters swappable without
editing any source file.

How to run
----------
The Config is produced automatically from defaults; no config file is required::

    python -m src.train                 # uses default Config (= unet/resnet34)
    python -m src.train --config cfg.yaml --epochs 80 --lr 2e-4
    python -m src.infer --ckpt runs/<name>/best.pt --config cfg.yaml

Every CLI flag overrides the loaded config (see each script's ``--help``).
Trainings save the resolved config to ``runs/<name>/config.yaml`` (and ``.json``)
so inference/evaluation can restore it from the checkpoint alone.
"""

from __future__ import annotations

import json
import dataclasses
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, List

import yaml

# --- Data locations (single source of truth for train.py and evaluate.py) ---
DATA_ROOT = Path("MAGFiLO_1.0_Kaggle_2026")
TRAIN_JSON = DATA_ROOT / "train" / "MAGFiLO_1.0_Annotations_kaggle2026_train.json"
TRAIN_IMAGES = DATA_ROOT / "train" / "train_images"
TEST_IMAGES = DATA_ROOT / "test" / "test_images"


@dataclass
class ModelConfig:
    arch: str = "unet"                 # unet | unetpp | deeplabv3plus | fpn | pan | scssnet
    encoder: str = "resnet34"
    encoder_weights: str = "imagenet"
    decoder_attention: Any = None      # None | "scse"
    in_channels: int = 1
    out_channels: int = 1
    decoder_channels: tuple = (128, 64, 32, 16)  # SCSS-Net decoder channel progression
    decoder_dropout: float = 0.0                  # SCSS-Net dropout (applied on deeper levels)


@dataclass
class LossConfig:
    dice_weight: float = 1.0
    focal_weight: float = 0.0
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    tversky_weight: float = 0.0
    tversky_alpha: float = 0.3
    tversky_beta: float = 0.7


@dataclass
class InferenceConfig:
    tile: int = 512
    overlap: int = 256
    batch_size: int = 8
    tta: bool = False
    tta_transforms: List[str] = field(default_factory=lambda: ["rot90", "fliplr"])
    multi_scale: bool = False
    scales: List[float] = field(default_factory=lambda: [1.0, 0.5])


@dataclass
class PostProcessConfig:
    threshold: float = 0.5
    close_kernel: int = 7
    min_area: int = 60
    refine: Any = None                  # None | "crf"


def _coerce_dc(dc_type, data: dict):
    """Rebuild a dataclass from a dict, coercing numeric fields.

    PyYAML parses some float spellings (e.g. ``3e-4``, ``1e-4``) as strings,
    so we convert ``float``/``int`` fields when the raw value is the wrong type.
    Nested dataclasses are handled recursively; ``Any`` / list / str fields are
    passed through unchanged.
    """
    out = {}
    for f in dataclasses.fields(dc_type):
        if f.name not in data:
            continue
        v = data[f.name]
        if dataclasses.is_dataclass(f.type):
            out[f.name] = _coerce_dc(f.type, v) if isinstance(v, dict) else v
        elif f.type is float and not isinstance(v, float):
            out[f.name] = float(v)
        elif f.type is int and not isinstance(v, int):
            out[f.name] = int(v)
        else:
            out[f.name] = v
    return dc_type(**out)


@dataclass
class Config:
    name: str = "experiment"
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    augment: List[dict] = field(default_factory=lambda: [
        {"name": "flip_rot"},
        {"name": "gamma", "prob": 0.7, "range": [0.8, 1.25]},
        {"name": "contrast", "prob": 0.7, "alpha": [0.85, 1.15], "beta": [-15, 15]},
        {"name": "blur", "prob": 0.3, "ksize": 3, "sigma": [0.3, 1.0]},
    ])
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    postprocess: PostProcessConfig = field(default_factory=PostProcessConfig)

    # Training
    epochs: int = 20
    crop_size: int = 512
    batch_size: int = 6
    accum_steps: int = 1
    steps_per_epoch: int = 350
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 0
    grad_clip_norm: float = 0.0         # 0 = no clipping
    val_frac: float = 0.1
    workers: int = 4
    pos_bias: float = 0.85

    # --- Serialization ---------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        # Only known keys are honored; nested configs are rebuilt from their
        # dataclasses so missing fields fall back to defaults. Numeric fields
        # are coerced defensively because some YAML float spellings (e.g.
        # ``3e-4``) are parsed as strings by PyYAML.
        d = dict(d)
        model = _coerce_dc(ModelConfig, d.pop("model", {}))
        loss = _coerce_dc(LossConfig, d.pop("loss", {}))
        inference = _coerce_dc(InferenceConfig, d.pop("inference", {}))
        postprocess = _coerce_dc(PostProcessConfig, d.pop("postprocess", {}))
        augment = d.pop("augment", None)
        cfg = _coerce_dc(cls, d)
        cfg.model, cfg.loss = model, loss
        cfg.inference, cfg.postprocess = inference, postprocess
        if augment is not None:
            cfg.augment = augment
        return cfg

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f))

    def save(self, run_dir: str | Path) -> None:
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        self.to_yaml(Path(run_dir) / "config.yaml")
        # Also keep a JSON mirror for easy inspection.
        (Path(run_dir) / "config.json").write_text(json.dumps(self.to_dict(), indent=2))
