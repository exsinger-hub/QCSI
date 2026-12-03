"""The two SAR generators used in the paper.

The default constructors intentionally retain the original module and attribute
names so checkpoints from the research runs load with ``strict=True``.  Smaller
width/depth settings are available in the smoke-test config only; they are not
the published models.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = nn.GroupNorm(16, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = nn.GroupNorm(16, cout)
        self.skip = None if (cin == cout and stride == 1) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.GroupNorm(16, cout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return F.silu(h + (x if self.skip is None else self.skip(x)))


class SetFuseUNet(nn.Module):
    """Flexible-subset mean/max fusion U-Net used for SAR U-Net."""

    def __init__(self, width: tuple[int, ...] = (64, 128, 256, 512), blocks: int = 2,
                 n_roles: int = 2):
        super().__init__()
        self.stems = nn.ModuleList([nn.Conv2d(2, width[0], 3, 1, 1),
                                    nn.Conv2d(13, width[0], 3, 1, 1)])
        self.enc = nn.ModuleList()
        cin = width[0]
        for i, w in enumerate(width):
            layers = [ResBlock(cin, w, 1 if i == 0 else 2)] + [ResBlock(w, w) for _ in range(blocks - 1)]
            self.enc.append(nn.Sequential(*layers))
            cin = w
        self.fuse = nn.ModuleList([nn.Conv2d(2 * w, w, 1) for w in width])
        self.film = nn.ModuleList([nn.Linear(n_roles, 2 * w) for w in width])
        self.dec = nn.ModuleList()
        for i in range(len(width) - 1, 0, -1):
            self.dec.append(nn.Sequential(ResBlock(width[i] + width[i - 1], width[i - 1]),
                                           ResBlock(width[i - 1], width[i - 1])))
        self.head = nn.Conv2d(width[0], 13, 1)

    def encode(self, x: torch.Tensor, role: int) -> list[torch.Tensor]:
        h = self.stems[role](x)
        feats = []
        for stage in self.enc:
            h = stage(h)
            feats.append(h)
        return feats

    def forward(self, sar: torch.Tensor, opt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Inputs are SAR (B,2,H,W), cloudy optical (B,13,H,W), and Bx2 mask."""

        f_sar, f_opt = self.encode(sar, 0), self.encode(opt, 1)
        m = mask[:, :, None, None, None]
        fused = []
        for lvl, (a, b) in enumerate(zip(f_sar, f_opt)):
            st = torch.stack([a, b], 1)
            cnt = m.sum(1).clamp_min(1)
            mean = (st * m).sum(1) / cnt
            mx = st.masked_fill(m == 0, float("-inf")).amax(1)
            h = self.fuse[lvl](torch.cat([mean, mx], 1))
            g, s = self.film[lvl](mask).chunk(2, 1)
            fused.append(h * (1 + g[:, :, None, None]) + s[:, :, None, None])
        h = fused[-1]
        for i, block in enumerate(self.dec):
            skip = fused[-2 - i]
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = block(torch.cat([h, skip], 1))
        return self.head(h)


def partition(x: torch.Tensor, window: int) -> torch.Tensor:
    b, r, h, w, c = x.shape
    return (x.reshape(b, r, h // window, window, w // window, window, c)
            .permute(0, 2, 4, 1, 3, 5, 6).reshape(-1, r * window * window, c))


def unpartition(x: torch.Tensor, b: int, r: int, h: int, w: int, window: int) -> torch.Tensor:
    c = x.shape[-1]
    return (x.reshape(b, h // window, w // window, r, window, window, c)
            .permute(0, 3, 1, 4, 2, 5, 6).reshape(b, r, h, w, c))


class SourceWindowBlock(nn.Module):
    def __init__(self, dim: int, heads: int, shift: bool = False, window: int = 8):
        super().__init__()
        self.heads, self.window, self.shift = heads, window, window // 2 if shift else 0
        self.position = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self._mask_cache: dict[tuple[int, int, int, str], torch.Tensor] = {}

    def spatial_mask(self, h: int, w: int, r: int, device: torch.device) -> torch.Tensor:
        key = (h, w, r, str(device))
        if key not in self._mask_cache:
            ws, shift = self.window, self.shift
            labels = torch.zeros((1, r, h, w, 1), device=device)
            slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
            n = 0
            for a in slices:
                for b in slices:
                    labels[:, :, a, b, :] = n
                    n += 1
            labels = partition(labels, ws).squeeze(-1)
            different = labels.unsqueeze(1) != labels.unsqueeze(2)
            self._mask_cache[key] = torch.zeros_like(different, dtype=torch.float32).masked_fill(different, -100.0)
        return self._mask_cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, r, h, w, c = x.shape
        if h % self.window or w % self.window:
            raise ValueError(f"feature map {(h, w)} must be divisible by attention window {self.window}")
        pos = self.position(x.permute(0, 1, 4, 2, 3).reshape(b * r, c, h, w))
        x = x + pos.reshape(b, r, c, h, w).permute(0, 1, 3, 4, 2)
        z = self.norm1(x)
        shift = self.shift if min(h, w) > self.window else 0
        if shift:
            z = torch.roll(z, shifts=(-shift, -shift), dims=(2, 3))
        windows = partition(z, self.window)
        nw, n, _ = windows.shape
        q, k, v = (self.qkv(windows).reshape(nw, n, 3, self.heads, c // self.heads)
                   .permute(2, 0, 3, 1, 4).unbind(0))
        attn_mask = self.spatial_mask(h, w, r, x.device).repeat(b, 1, 1).unsqueeze(1) if shift else None
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        z = self.proj(z.transpose(1, 2).reshape(nw, n, c))
        z = unpartition(z, b, r, h, w, self.window)
        if shift:
            z = torch.roll(z, shifts=(shift, shift), dims=(2, 3))
        x = x + z
        return x + self.mlp(self.norm2(x))


class Merge(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm, self.proj = nn.LayerNorm(4 * dim), nn.Linear(4 * dim, 2 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x[:, :, 0::2, 0::2], x[:, :, 1::2, 0::2],
                       x[:, :, 0::2, 1::2], x[:, :, 1::2, 1::2]], dim=-1)
        return self.proj(self.norm(x))


class SourceReadout(nn.Module):
    """Learned query pooling across only present source tokens."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.score = nn.Linear(dim, 1)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.score(self.norm(x)).softmax(dim=1)
        return self.proj((weights * x).sum(dim=1, keepdim=True))


class Expand(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, 2 * dim)
        self.join = nn.Linear(dim, dim // 2)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        _, _, h, w, _ = x.shape
        y = self.proj(x[:, 0]).permute(0, 3, 1, 2)
        y = F.pixel_shuffle(y, 2).permute(0, 2, 3, 1).unsqueeze(1)
        return self.join(torch.cat([y, skip], dim=-1))


class SourceTokenTransformer(nn.Module):
    """Native variable-source transformer (14,119,809 parameters by default)."""

    def __init__(self, widths: tuple[int, ...] = (64, 128, 256, 512),
                 depths: tuple[int, ...] = (2, 2, 4, 2), patch_size: int = 4,
                 window: int = 8):
        super().__init__()
        if len(widths) != len(depths):
            raise ValueError("widths and depths must have equal length")
        self.patch_size = patch_size
        self.window = window
        self.stems = nn.ModuleList([nn.Conv2d(ch, widths[0], patch_size, patch_size) for ch in (2, 13)])
        self.role_embedding = nn.Parameter(torch.empty(2, widths[0]))
        nn.init.trunc_normal_(self.role_embedding, std=0.02)
        self.encoder = nn.ModuleList([
            nn.Sequential(*[SourceWindowBlock(c, max(1, c // 32), shift=(j % 2 == 1), window=window)
                            for j in range(d)])
            for c, d in zip(widths, depths)])
        self.merge = nn.ModuleList([Merge(c) for c in widths[:-1]])
        self.readout = nn.ModuleList([SourceReadout(c) for c in widths])
        self.expand = nn.ModuleList([Expand(c) for c in reversed(widths[1:])])
        self.decoder = nn.ModuleList([
            nn.Sequential(SourceWindowBlock(c, max(1, c // 32), window=window),
                          SourceWindowBlock(c, max(1, c // 32), shift=True, window=window))
            for c in reversed(widths[:-1])])
        self.head = nn.Sequential(nn.Conv2d(widths[0], 13 * patch_size**2, 3, padding=1),
                                  nn.PixelShuffle(patch_size))
        self.refine = nn.Sequential(nn.Conv2d(13, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 13, 3, padding=1))

    def forward_sources(self, sources: Mapping[int, torch.Tensor]) -> torch.Tensor:
        """Forward a nonempty mapping: ``{0: SAR}``, ``{1: optical}``, or both."""

        if not sources or not set(sources).issubset({0, 1}):
            raise ValueError("Require a nonempty subset of the two source roles")
        tokens = []
        divisor = self.patch_size * (2 ** (len(self.encoder) - 1)) * self.window
        for role in sorted(sources):
            value = sources[role]
            if value.shape[-2] % divisor or value.shape[-1] % divisor:
                raise ValueError(f"spatial dimensions must be multiples of {divisor}")
            token = self.stems[role](value).permute(0, 2, 3, 1)
            tokens.append(token + self.role_embedding[role].to(token.dtype))
        x = torch.stack(tokens, dim=1)
        skips = []
        for i, stage in enumerate(self.encoder):
            x = stage(x)
            skips.append(self.readout[i](x))
            if i < len(self.merge):
                x = self.merge[i](x)
        x = skips[-1]
        for up, stage, skip in zip(self.expand, self.decoder, reversed(skips[:-1])):
            x = stage(up(x, skip))
        y = self.head(x[:, 0].permute(0, 3, 1, 2))
        y = y + self.refine(y)
        if 1 in sources:
            y = y + sources[1]
        return y

    def forward(self, sar: torch.Tensor, opt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Legacy Bx2-mask adapter, grouping rows by their native source set."""

        if mask.ndim != 2 or mask.shape[1] != 2 or not bool(((mask == 0) | (mask == 1)).all()):
            raise ValueError("mask must be Bx2 binary retained-source indicators")
        codes = mask[:, 0].to(torch.int64) + 2 * mask[:, 1].to(torch.int64)
        if bool((codes == 0).any()):
            raise ValueError("Empty source sets are not supported")
        ys, ids = [], []
        for code in (1, 2, 3):
            idx = torch.where(codes == code)[0]
            if not len(idx):
                continue
            sources: dict[int, torch.Tensor] = {}
            if code & 1:
                sources[0] = sar.index_select(0, idx)
            if code & 2:
                sources[1] = opt.index_select(0, idx)
            ys.append(self.forward_sources(sources))
            ids.append(idx)
        return torch.cat(ys, dim=0).index_select(0, torch.cat(ids).argsort())


# Kept for compatibility with the transformer source tree and old checkpoints.
TransformerSetFuseUNet = SourceTokenTransformer


def build_model(cfg: Mapping[str, Any]) -> nn.Module:
    model_cfg = dict(cfg.get("model", {}))
    architecture = str(cfg.get("architecture", "unet")).lower().replace("-", "_")
    if architecture in {"unet", "sar_unet", "setfuse_unet"}:
        width = tuple(model_cfg.get("width", model_cfg.get("widths", (64, 128, 256, 512))))
        return SetFuseUNet(width=width, blocks=int(model_cfg.get("blocks", 2)),
                           n_roles=int(model_cfg.get("n_roles", 2)))
    if architecture in {"transformer", "sar_transformer", "source_token_transformer"}:
        widths = tuple(model_cfg.get("widths", (64, 128, 256, 512)))
        depths = tuple(model_cfg.get("depths", (2, 2, 4, 2)))
        return SourceTokenTransformer(widths=widths, depths=depths,
                                      patch_size=int(model_cfg.get("patch_size", 4)),
                                      window=int(model_cfg.get("window", 8)))
    raise ValueError(f"unknown SAR architecture: {architecture}")

