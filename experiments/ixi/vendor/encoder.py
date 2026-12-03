"""Vendored four-layer MRI-A convolutional encoder."""

import torch
from torch import nn


class _FallbackConvEncoder(nn.Module):
    """x[B,1,H,W] -> f[B,C,H/4,W/4]. The paper uses this convolutional path."""

    def __init__(self, in_ch: int = 1, width: int = 64, out_ch: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, 1, 1),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, 2, 1),
            nn.GroupNorm(8, width),
            nn.GELU(),  # /2
            nn.Conv2d(width, width * 2, 3, 1, 1),
            nn.GroupNorm(8, width * 2),
            nn.GELU(),
            nn.Conv2d(width * 2, out_ch, 3, 2, 1),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),  # /4
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Encoder(nn.Module):
    """Preserve the original encoder._fallback.net checkpoint namespace."""

    def __init__(self, out_ch=256, in_ch=1, use_sam2=False):
        super().__init__()
        if use_sam2:
            raise ValueError("This testbed uses the convolutional encoder")
        self.out_ch = int(out_ch)
        self.in_ch = int(in_ch)
        self.is_fallback = True
        self._fallback = _FallbackConvEncoder(self.in_ch, 64, self.out_ch)

    def forward(self, x):
        return self._fallback(x)
