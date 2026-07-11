"""Model factory for filament segmentation."""

import segmentation_models_pytorch as smp
import torch


def build_model(arch="unet", encoder="resnet34", in_channels=1):
    """Build a binary segmentation network.

    U-Net with an ImageNet-pretrained encoder. ``in_channels=1`` because the
    H-alpha observations are grayscale; smp adapts the pretrained stem by
    summing kernel weights across the RGB axis.
    """
    cls = {"unet": smp.Unet, "unetpp": smp.UnetPlusPlus}[arch]
    return cls(
        encoder_name=encoder,
        encoder_weights="imagenet",
        in_channels=in_channels,
        classes=1,
        activation=None,
    )


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
