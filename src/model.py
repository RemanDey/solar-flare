"""Model factory for filament segmentation.

Architectures are registered in :data:`ARCHS` and built from a
:class:`~src.config.ModelConfig`, so swapping backbone / architecture / decoder
attention is a one-line config change. ``in_channels=1`` because the H-alpha
observations are grayscale; ``smp`` adapts the pretrained stem by summing kernel
weights across the RGB axis.

How to run
----------
Not executed directly. Used by ``train.py`` / ``infer.py`` / ``evaluate.py``::

    python -m src.train --arch unetpp --encoder efficientnet-b4 --decoder-attention scse
    # or, equivalently, via config: model.arch / model.encoder / model.decoder_attention

Available architectures: ``unet``, ``unetpp``, ``deeplabv3plus``, ``fpn``, ``pan``, ``scssnet``.
"""

import torch
from segmentation_models_pytorch import (
    Unet, UnetPlusPlus, DeepLabV3Plus, FPN, PAN,
)

from .config import ModelConfig
from .scssnet import SCSSNet


def _base_kwargs(cfg: ModelConfig) -> dict:
    return dict(
        encoder_name=cfg.encoder,
        encoder_weights=cfg.encoder_weights,
        in_channels=cfg.in_channels,
        classes=cfg.out_channels,
        activation=None,
    )


def _build_unet(cfg: ModelConfig):
    kw = _base_kwargs(cfg)
    if cfg.decoder_attention:
        kw["decoder_attention_type"] = cfg.decoder_attention
    return Unet(**kw)


def _build_unetpp(cfg: ModelConfig):
    kw = _base_kwargs(cfg)
    if cfg.decoder_attention:
        kw["decoder_attention_type"] = cfg.decoder_attention
    return UnetPlusPlus(**kw)


def _build_deeplabv3plus(cfg: ModelConfig):
    return DeepLabV3Plus(**_base_kwargs(cfg))


def _build_fpn(cfg: ModelConfig):
    return FPN(**_base_kwargs(cfg))


def _build_pan(cfg: ModelConfig):
    return PAN(**_base_kwargs(cfg))


def _build_scssnet(cfg: ModelConfig):
    return SCSSNet(
        encoder_name=cfg.encoder,
        encoder_weights=cfg.encoder_weights,
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        decoder_channels=cfg.decoder_channels,
        dropout=cfg.decoder_dropout,
    )


# name -> builder(cfg) -> nn.Module
ARCHS = {
    "unet": _build_unet,
    "unetpp": _build_unetpp,
    "deeplabv3plus": _build_deeplabv3plus,
    "fpn": _build_fpn,
    "pan": _build_pan,
    "scssnet": _build_scssnet,
}


def build_model(cfg: ModelConfig) -> torch.nn.Module:
    """Build a segmentation network from a ModelConfig."""
    try:
        builder = ARCHS[cfg.arch]
    except KeyError:
        raise ValueError(
            f"unknown arch '{cfg.arch}'. choose from {sorted(ARCHS)}"
        ) from None
    return builder(cfg)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
