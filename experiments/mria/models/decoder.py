"""FiLM decoder; original parameter names and initialization."""
import torch
from torch import nn
from torch.nn import functional as F

class FiLMResBlock(nn.Module):

    def __init__(self, c_in: int, c_out: int, d_t: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, 1, 1)
        self.norm1 = nn.GroupNorm(min(8, c_out), c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1)
        self.norm2 = nn.GroupNorm(min(8, c_out), c_out)
        self.film = nn.Linear(d_t, 4 * c_out)
        self.skip = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, 1)
        self.c_out = c_out

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B = t.shape[0]
        (g1, b1, g2, b2) = self.film(t).split(self.c_out, dim=-1)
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

    def __init__(self, c: int=256, d_t: int=128, out_ch: int=1):
        super().__init__()
        c2 = c // 2
        c4 = c // 4
        c8 = c // 8
        self.in_block = FiLMResBlock(c, c, d_t)
        self.down1 = nn.Conv2d(c, c, 3, 2, 1)
        self.enc1 = FiLMResBlock(c, c, d_t)
        self.down2 = nn.Conv2d(c, c, 3, 2, 1)
        self.bottleneck = FiLMResBlock(c, c, d_t)
        self.up1 = nn.ConvTranspose2d(c, c, 2, 2)
        self.dec1 = FiLMResBlock(c + c, c, d_t)
        self.up2 = nn.ConvTranspose2d(c, c2, 2, 2)
        self.dec2 = FiLMResBlock(c2 + c, c2, d_t)
        self.up3 = nn.ConvTranspose2d(c2, c4, 2, 2)
        self.dec3 = FiLMResBlock(c4, c4, d_t)
        self.up4 = nn.ConvTranspose2d(c4, c8, 2, 2)
        self.dec4 = FiLMResBlock(c8, c8, d_t)
        self.head = nn.Conv2d(c8, out_ch, 1)

    def encode_target(self, z: torch.Tensor, t: torch.Tensor) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        s0 = self.in_block(z, t)
        s1 = self.enc1(self.down1(s0), t)
        x = self.bottleneck(self.down2(s1), t)
        return ((s0, s1), x)

    def decode_target(self, bottleneck: torch.Tensor, skips: tuple[torch.Tensor, torch.Tensor], t: torch.Tensor) -> torch.Tensor:
        (s0, s1) = skips
        x = bottleneck
        x = self.up1(x)
        x = self.dec1(torch.cat([x, s1], 1), t)
        x = self.up2(x)
        x = self.dec2(torch.cat([x, s0], 1), t)
        x = self.dec3(self.up3(x), t)
        x = self.dec4(self.up4(x), t)
        return torch.sigmoid(self.head(x))

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        (skips, bottleneck) = self.encode_target(z, t)
        return self.decode_target(bottleneck, skips, t)
