"""Flexible-subset SAR-optical generator.

Each available source is encoded by a role-specific stem and a shared residual encoder. At every scale,
features are fused by masked mean and masked max over the retained sources, and the fused features are
modulated by SAR presence and retained optical count (FiLM). A U-Net decoder predicts the clear image.
Training samples retained subsets, so every nonempty subset is a native input.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = nn.GroupNorm(16, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = nn.GroupNorm(16, cout)
        self.skip = (
            None
            if (cin == cout and stride == 1)
            else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.GroupNorm(16, cout))
        )

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return F.silu(h + (x if self.skip is None else self.skip(x)))


class SetFuseUNet(nn.Module):
    def __init__(self, width=(64, 128, 256, 512), blocks=2, n_roles=2):
        super().__init__()
        self.stems = nn.ModuleList(
            [nn.Conv2d(2, width[0], 3, 1, 1), nn.Conv2d(13, width[0], 3, 1, 1)]
        )
        self.enc = nn.ModuleList()
        cin = width[0]
        for i, w in enumerate(width):
            layers = [ResBlock(cin, w, 1 if i == 0 else 2)] + [
                ResBlock(w, w) for _ in range(blocks - 1)
            ]
            self.enc.append(nn.Sequential(*layers))
            cin = w
        self.fuse = nn.ModuleList([nn.Conv2d(2 * w, w, 1) for w in width])
        self.film = nn.ModuleList([nn.Linear(n_roles, 2 * w) for w in width])
        self.dec = nn.ModuleList()
        for i in range(len(width) - 1, 0, -1):
            self.dec.append(
                nn.Sequential(
                    ResBlock(width[i] + width[i - 1], width[i - 1]),
                    ResBlock(width[i - 1], width[i - 1]),
                )
            )
        self.head = nn.Conv2d(width[0], 13, 1)

    def encode(self, x, role):
        h = self.stems[role](x)
        feats = []
        for stage in self.enc:
            h = stage(h)
            feats.append(h)
        return feats

    def forward(self, sar, opt, mask):
        if opt.ndim != 5 or opt.shape[1:3] != (3, 13) or mask.shape != (sar.shape[0], 4):
            raise ValueError("Expected SAR [B,2,H,W], optical [B,3,13,H,W], mask [B,4]")
        if not bool(((mask == 0) | (mask == 1)).all()) or not bool((mask.sum(1) > 0).all()):
            raise ValueError("Only binary nonempty native subsets are executable")
        b = sar.shape[0]
        # Absent inputs are removed before encoding, including NaN/Inf placeholders.
        sar = torch.where(mask[:, 0, None, None, None].bool(), sar, 0)
        opt = torch.where(mask[:, 1:, None, None, None].bool(), opt, 0)
        s = self.encode(sar, 0)
        o = self.encode(opt.flatten(0, 1), 1)
        m = mask[:, :, None, None, None]
        composition = torch.stack([mask[:, 0], mask[:, 1:].sum(1)], 1)
        fused = []
        for level, (a, z) in enumerate(zip(s, o)):
            z = z.reshape(b, 3, *z.shape[1:])
            st = torch.cat([a[:, None], z], 1)
            # Widen accumulation so a slot permutation does not alter a rounded
            # mean before TF32 convolution. BF16 values sum exactly enough in
            # FP32; FP32 engineering/evaluation paths use FP64 accumulation.
            accumulation = (
                torch.float32 if st.dtype in (torch.bfloat16, torch.float16) else torch.float64
            )
            mean = torch.where(m.bool(), st, 0).sum(1, dtype=accumulation).float() / m.sum(1)
            maximum = st.masked_fill(~m.bool(), float("-inf")).amax(1)
            h = self.fuse[level](torch.cat([mean, maximum], 1))
            gamma, beta = self.film[level](composition).chunk(2, 1)
            fused.append(h * (1 + gamma[:, :, None, None]) + beta[:, :, None, None])
        h = fused[-1]
        for i, block in enumerate(self.dec):
            skip = fused[-2 - i]
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = block(torch.cat([h, skip], 1))
        return self.head(h)
