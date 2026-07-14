"""Model factory for filament segmentation.

Aggregates all available architectures (both from ``smp`` and the custom
:class:`~src.scssnet.SCSSNet`) and exposes a single :func:`build_model`
entry point driven by :class:`~src.config.ModelConfig`.

Models receive 1-channel grayscale H-alpha images (normalized) and predict
a single-channel probability map. ``smp`` adapts pretrained RGB stems by
summing kernel weights across the input channel axis.

Available architectures
-----------------------
================  =========================================================
Name              Builder
================  =========================================================
``unet``          :func:`smp.Unet`
``unetpp``        :func:`smp.UnetPlusPlus`
``deeplabv3plus`` :func:`smp.DeepLabV3Plus`
``fpn``           :func:`smp.FPN`
``pan``           :func:`smp.PAN`
``scssnet``       :class:`~src.scssnet.SCSSNet` (local custom impl.)
================  =========================================================

Any ``smp``-compatible encoder can be used (resnet34, efficientnet-b4,
tu-convnext_tiny, tu-swin_tiny, etc.).

How to run
----------
Not executed directly. Used by ``train.py`` / ``infer.py`` / ``evaluate.py``::

    python -m src.train --arch unetpp --encoder efficientnet-b4 --decoder-attention scse
    # equivalent via config:
    #   model.arch = unetpp
    #   model.encoder = efficientnet-b4
    #   model.decoder_attention = scse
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
