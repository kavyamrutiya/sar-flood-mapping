"""
models/unet.py — Compact U-Net encoder-decoder for binary SAR segmentation.

Architecture
------------
  Encoder (4 levels):
    Block 0: Conv(5→32)  + Conv(32→32)   + MaxPool  → 128×128
    Block 1: Conv(32→64) + Conv(64→64)   + MaxPool  → 64×64
    Block 2: Conv(64→128)+ Conv(128→128) + MaxPool  → 32×32
    Block 3: Conv(128→256)+Conv(256→256) + MaxPool  → 16×16

  Bottleneck:
    Conv(256→512) + Conv(512→512)

  Decoder (4 levels, with skip connections):
    Up + Conv → same spatial resolution as encoder counterpart

  Output Head:
    Conv(32→1) → raw logits (or probabilities if return_sigmoid=True)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive Conv2d-BN-ReLU blocks."""

    def __init__(self, in_ch: int, out_ch: int, mid_ch: int | None = None):
        super().__init__()
        if mid_ch is None:
            mid_ch = out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch,  mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """Encoder step: DoubleConv → MaxPool."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.conv(x)
        return self.pool(skip), skip


class Up(nn.Module):
    """Decoder step: bilinear upsample → concat skip → DoubleConv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        dh = skip.shape[2] - x.shape[2]
        dw = skip.shape[3] - x.shape[3]
        x  = F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class CompactUNet(nn.Module):
    """
    Compact U-Net for binary water / non-water segmentation.
    Outputs raw logits by default (for BCEWithLogitsLoss with pos_weight).
    """

    def __init__(self, in_channels: int = 5, base_filters: int = 32):
        super().__init__()
        f = base_filters

        # Encoder
        self.down1 = Down(in_channels, f)
        self.down2 = Down(f,      f * 2)
        self.down3 = Down(f * 2,  f * 4)
        self.down4 = Down(f * 4,  f * 8)

        # Bottleneck
        self.bottleneck = DoubleConv(f * 8, f * 16)

        # Decoder
        self.up4 = Up(f * 16, f * 8,  f * 8)
        self.up3 = Up(f * 8,  f * 4,  f * 4)
        self.up2 = Up(f * 4,  f * 2,  f * 2)
        self.up1 = Up(f * 2,  f,      f)

        # Output head
        self.output_conv = nn.Conv2d(f, 1, kernel_size=1)

    def forward(self, x: torch.Tensor, return_sigmoid: bool = False) -> torch.Tensor:
        # Encode
        x, s1 = self.down1(x)
        x, s2 = self.down2(x)
        x, s3 = self.down3(x)
        x, s4 = self.down4(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decode
        x = self.up4(x, s4)
        x = self.up3(x, s3)
        x = self.up2(x, s2)
        x = self.up1(x, s1)

        logits = self.output_conv(x)
        if return_sigmoid:
            return torch.sigmoid(logits)
        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
