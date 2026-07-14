"""Custom SCSSNet architecture for solar filament segmentation.

SCSSNet is a simple encoder-decoder built on top of any ``smp`` encoder.
It differs from ``smp.Unet`` in that its decoder can be configured with
a custom channel progression and per-level dropout, making it lighter than
the default U-Net decoder.

Architecture::

    Input (1, H, W)
        │
    Encoder (smp) ───► features[0..4]
                            │
                    SCSSNetDecoder
                    (bilinear up + skip + DeconvBlock x N)
                            │
                       Conv2d(1,1) head
                            │
                    Output (1, H, W)

How to run
----------
Not executed directly. Instantiated by :func:`src.model.build_model` when
``Config.model.arch == 'scssnet'``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.encoders import get_encoder


class DeconvBlock(nn.Module):
    """Two consecutive Conv3x3-BN-ReLU blocks with optional dropout.

    Parameters
    ----------
    in_channels : int
    out_channels : int
    use_bn : bool
        Whether to include batch normalisation.
    dropout : float
        Dropout probability applied after the second activation (0 = no dropout).
    """

    def __init__(self, in_channels, out_channels, use_bn=True, dropout=0.0):
        super().__init__()
        self.use_dropout = dropout > 0
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout) if self.use_dropout else None

    def forward(self, x):
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        if self.dropout is not None:
            x = self.dropout(x)
        return x


class SCSSNetDecoder(nn.Module):
    """Progressive upsampling decoder with learned skip fusion.

    Iterates through ``decoder_channels`` in order, each level:
        1. Bilinearly upsamples the previous decoder output.
        2. Concatenates the corresponding encoder skip feature.
        3. Applies a :class:`DeconvBlock`.

    Parameters
    ----------
    encoder_channels : list[int]
        Output channels of each encoder stage (from ``smp`` encoder metadata).
    decoder_channels : tuple[int]
        Number of output channels for each decoder level (deep to shallow).
    use_bn : bool
    dropout : float
        Dropout applied on the two deepest decoder levels.
    """

    def __init__(self, encoder_channels, decoder_channels, use_bn=True, dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.n_layers = len(decoder_channels)

        skip_start = len(encoder_channels) - self.n_layers - 1
        skip_indices = list(range(skip_start, len(encoder_channels) - 1))

        for i in range(self.n_layers):
            skip_ch = encoder_channels[skip_indices[i]]
            if i == 0:
                in_ch = encoder_channels[-1] + skip_ch
            else:
                in_ch = decoder_channels[i - 1] + skip_ch
            out_ch = decoder_channels[i]
            do = dropout if i >= self.n_layers - 2 else 0.0
            self.blocks.append(DeconvBlock(in_ch, out_ch, use_bn=use_bn, dropout=do))

    def forward(self, features):
        skip_start = len(features) - self.n_layers - 1
        x = features[-1]
        for i in range(self.n_layers):
            skip = features[skip_start + i]
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = torch.cat([x, skip], dim=1)
            x = self.blocks[i](x)
        return x


class SCSSNet(nn.Module):
    """SCSSNet: a lightweight encoder-decoder for filament segmentation.

    Wraps an ``smp`` encoder with a custom :class:`SCSSNetDecoder` and a
    1x1 convolution head. Supports any encoder that ``smp`` provides.

    Parameters
    ----------
    encoder_name : str
        Name of the ``smp`` encoder (e.g. ``"resnet34"``).
    encoder_weights : str or None
        Pretrained weights source.
    in_channels : int
        Input image channels (1 for grayscale).
    out_channels : int
        Output channels (1 for binary segmentation).
    decoder_channels : tuple[int]
        Channel progression of the decoder (deep to shallow).
    use_bn : bool
    dropout : float
        Dropout applied on deeper decoder levels.

    Shape
    -----
    * Input: ``(B, 1, H, W)``
    * Output: ``(B, 1, H, W)`` -- logits (no sigmoid).
    """

    def __init__(
        self,
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=1,
        out_channels=1,
        decoder_channels=(128, 64, 32, 16),
        use_bn=True,
        dropout=0.0,
    ):
        super().__init__()
        self.encoder = get_encoder(
            encoder_name,
            weights=encoder_weights,
            in_channels=in_channels,
        )
        self.decoder = SCSSNetDecoder(
            self.encoder.out_channels,
            decoder_channels,
            use_bn=use_bn,
            dropout=dropout,
        )
        self.head = nn.Conv2d(decoder_channels[-1], out_channels, 1)

    def forward(self, x):
        features = self.encoder(x)
        x = self.decoder(features)
        x = F.interpolate(x, size=features[0].shape[-2:], mode="nearest")
        x = self.head(x)
        return x
