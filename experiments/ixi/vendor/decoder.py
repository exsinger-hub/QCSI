"""Vendored MRI-A FiLM UNet decoder; original parameter names and operations."""

from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F


class FiLMResBlock(nn.Module):
    """Residual block with per-sample FiLM modulation from the target token.

    gamma(t), beta(t) are produced by a linear layer and broadcast as
    ``[B, C, 1, 1]`` (batch-correct, no hardcoded batch size).
    """

    def __init__(self, c_in: int, c_out: int, d_t: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, 1, 1)
        self.norm1 = nn.GroupNorm(min(8, c_out), c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1)
        self.norm2 = nn.GroupNorm(min(8, c_out), c_out)
        # FiLM: produce (gamma, beta) for both conv stages.
        self.film = nn.Linear(d_t, 4 * c_out)
        self.skip = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, 1)
        self.c_out = c_out

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B = t.shape[0]
        g1, b1, g2, b2 = self.film(t).split(self.c_out, dim=-1)
        g1 = g1.view(B, -1, 1, 1)
        b1 = b1.view(B, -1, 1, 1)
        g2 = g2.view(B, -1, 1, 1)
        b2 = b2.view(B, -1, 1, 1)

        h = self.norm1(self.conv1(x))
        h = F.gelu(g1 * h + b1)
        h = self.norm2(self.conv2(h))
        h = F.gelu(g2 * h + b2)
        return h + self.skip(x)


class FiLMUNetDecoder(nn.Module):
    """z[B,C,h,w] + t_m -> y_hat[B,1,H,W] in [0,1] (upsamples x4 back to input res).

    UNet structure (>=3 FiLM stages, skip connections, residual blocks):

        contract:  z(64) --s0--> down(32) --s1--> down(16) = bottleneck
        expand:    16 -> 32 (+s1) -> 64 (+s0) -> 128 -> 256 -> head -> sigmoid

    Args:
        c:      channel width of z (default 256, matches encoder out_ch).
        d_t:    token dimension (default 128).
        out_ch: output channels (default 1).
    """

    def __init__(self, c: int = 256, d_t: int = 128, out_ch: int = 1):
        super().__init__()
        c2 = c // 2
        c4 = c // 4
        c8 = c // 8

        # ---- Contracting path (builds skips s0, s1) -----------------------
        self.in_block = FiLMResBlock(c, c, d_t)  # 64x64, -> s0
        self.down1 = nn.Conv2d(c, c, 3, 2, 1)  # 64 -> 32
        self.enc1 = FiLMResBlock(c, c, d_t)  # 32x32, -> s1
        self.down2 = nn.Conv2d(c, c, 3, 2, 1)  # 32 -> 16
        self.bottleneck = FiLMResBlock(c, c, d_t)  # 16x16

        # ---- Expanding path with skip connections -------------------------
        self.up1 = nn.ConvTranspose2d(c, c, 2, 2)  # 16 -> 32
        self.dec1 = FiLMResBlock(c + c, c, d_t)  # concat s1
        self.up2 = nn.ConvTranspose2d(c, c2, 2, 2)  # 32 -> 64
        self.dec2 = FiLMResBlock(c2 + c, c2, d_t)  # concat s0
        self.up3 = nn.ConvTranspose2d(c2, c4, 2, 2)  # 64 -> 128
        self.dec3 = FiLMResBlock(c4, c4, d_t)
        self.up4 = nn.ConvTranspose2d(c4, c8, 2, 2)  # 128 -> 256
        self.dec4 = FiLMResBlock(c8, c8, d_t)

        self.head = nn.Conv2d(c8, out_ch, 1)

    def forward(self, z, t):
        s0 = self.in_block(z, t)
        s1 = self.enc1(self.down1(s0), t)
        x = self.bottleneck(self.down2(s1), t)
        x = self.up1(x)
        x = self.dec1(torch.cat([x, s1], 1), t)
        x = self.up2(x)
        x = self.dec2(torch.cat([x, s0], 1), t)
        x = self.dec3(self.up3(x), t)
        x = self.dec4(self.up4(x), t)
        return torch.sigmoid(self.head(x))
