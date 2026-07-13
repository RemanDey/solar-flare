import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.encoders import get_encoder


class DeconvBlock(nn.Module):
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
