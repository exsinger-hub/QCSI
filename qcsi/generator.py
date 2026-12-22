from __future__ import annotations

from typing import Hashable, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .lattice import SubsetGenerator


class FiLMLayer(nn.Module):
    def __init__(self, cond_dim: int, num_features: int):
        super().__init__()
        self.proj = nn.Linear(cond_dim, num_features * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gb = self.proj(cond)
        gamma, beta = gb.chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return (1.0 + gamma) * x + beta


def _group_norm(channels: int) -> nn.GroupNorm:
    groups = 8
    while channels % groups != 0 and groups > 1:
        groups //= 2
    return nn.GroupNorm(groups, channels)


class ResConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = _group_norm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = _group_norm(out_ch)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)
            if in_ch != out_ch or stride != 1
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x))


class FiLMResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = _group_norm(out_ch)
        self.film1 = FiLMLayer(cond_dim, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = _group_norm(out_ch)
        self.film2 = FiLMLayer(cond_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.film1(self.norm1(self.conv1(x)), cond))
        h = self.film2(self.norm2(self.conv2(h)), cond)
        return F.silu(h + self.skip(x))


class ModalityEncoder(nn.Module):
    def __init__(self, in_ch: int = 1, feature_dim: int = 256, base_ch: int = 64):
        super().__init__()
        mid_ch = max(base_ch * 2, feature_dim // 2)
        self.stem = ResConvBlock(in_ch, base_ch, stride=1)
        self.down1 = ResConvBlock(base_ch, mid_ch, stride=2)
        self.down2 = ResConvBlock(mid_ch, feature_dim, stride=2)
        self.refine = ResConvBlock(feature_dim, feature_dim, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.down1(h)
        h = self.down2(h)
        return self.refine(h)


class HeMISPool(nn.Module):
    def forward(
        self,
        source_features: torch.Tensor,
        active_mask: torch.Tensor | None = None,
        soft_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, C, H, W = source_features.shape
        if soft_weights is not None:
            w = soft_weights.to(source_features.dtype)
            w_norm = w / (w.sum(dim=-1, keepdim=True) + 1e-12)
            w_view = w_norm.view(B, K, 1, 1, 1)
            mu = (w_view * source_features).sum(dim=1)
            var = (w_view * (source_features - mu.unsqueeze(1)) ** 2).sum(dim=1)
            return mu, var

        if active_mask is None:
            mu = source_features.mean(dim=1)
            var = ((source_features - mu.unsqueeze(1)) ** 2).mean(dim=1)
            return mu, var

        mask = active_mask.to(torch.bool)
        mus = []
        vars_ = []
        for b in range(B):
            idx = torch.nonzero(mask[b], as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                raise ValueError("active_mask must retain at least one source per sample")
            kept = source_features[b, idx]
            m_b = kept.mean(dim=0)
            v_b = ((kept - m_b.unsqueeze(0)) ** 2).mean(dim=0)
            mus.append(m_b)
            vars_.append(v_b)
        return torch.stack(mus, dim=0), torch.stack(vars_, dim=0)


class FiLMUNetDecoder(nn.Module):
    def __init__(
        self,
        in_ch: int = 512,
        out_ch: int = 1,
        cond_dim: int = 128,
        base_ch: int = 64,
    ):
        super().__init__()
        c1 = base_ch
        c2 = base_ch * 2
        c3 = base_ch * 4

        self.in_block = FiLMResBlock(in_ch, c2, cond_dim)
        self.down1 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc1 = FiLMResBlock(c3, c3, cond_dim)
        self.down2 = nn.Conv2d(c3, c3, kernel_size=3, stride=2, padding=1, bias=False)
        self.bottleneck = FiLMResBlock(c3, c3, cond_dim)

        self.up2 = nn.ConvTranspose2d(c3, c3, kernel_size=2, stride=2)
        self.dec2 = FiLMResBlock(c3 + c3, c3, cond_dim)
        self.up1 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec1 = FiLMResBlock(c2 + c2, c2, cond_dim)

        self.up_out1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec_out1 = FiLMResBlock(c1, c1, cond_dim)
        self.up_out2 = nn.ConvTranspose2d(c1, c1, kernel_size=2, stride=2)
        self.dec_out2 = FiLMResBlock(c1, c1, cond_dim)
        self.head = nn.Conv2d(c1, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, out_hw: tuple[int, int] | None = None) -> torch.Tensor:
        s0 = self.in_block(x, cond)
        s1 = self.enc1(self.down1(s0), cond)
        b = self.bottleneck(self.down2(s1), cond)

        u2 = self.up2(b)
        if u2.shape[-2:] != s1.shape[-2:]:
            u2 = F.interpolate(u2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, s1], dim=1), cond)

        u1 = self.up1(d2)
        if u1.shape[-2:] != s0.shape[-2:]:
            u1 = F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, s0], dim=1), cond)

        h = self.dec_out1(self.up_out1(d1), cond)
        h = self.dec_out2(self.up_out2(h), cond)
        if out_hw is not None and h.shape[-2:] != out_hw:
            h = F.interpolate(h, size=out_hw, mode="bilinear", align_corners=False)
        return torch.sigmoid(self.head(h))


class HeMISFiLMUNet(nn.Module):
    def __init__(
        self,
        n_roles: int = 4,
        n_targets: int = 4,
        in_ch: int = 1,
        out_ch: int = 1,
        feature_dim: int = 256,
        base_ch: int = 64,
        cond_dim: int = 128,
        per_role_encoders: bool = True,
    ):
        super().__init__()
        self.n_roles = n_roles
        self.n_targets = n_targets
        self.feature_dim = feature_dim
        self.per_role_encoders = per_role_encoders

        if per_role_encoders:
            self.encoders = nn.ModuleList(
                [ModalityEncoder(in_ch=in_ch, feature_dim=feature_dim, base_ch=base_ch) for _ in range(n_roles)]
            )
        else:
            self.shared_encoder = ModalityEncoder(in_ch=in_ch, feature_dim=feature_dim, base_ch=base_ch)

        self.target_embed = nn.Sequential(
            nn.Embedding(n_targets, cond_dim),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        self.hemis = HeMISPool()
        self.decoder = FiLMUNetDecoder(
            in_ch=feature_dim * 2,
            out_ch=out_ch,
            cond_dim=cond_dim,
            base_ch=base_ch,
        )

    def encode_source(self, x: torch.Tensor, role_id: int) -> torch.Tensor:
        if self.per_role_encoders:
            return self.encoders[role_id](x)
        return self.shared_encoder(x)

    def encode_sources(
        self,
        x_sources: torch.Tensor,
        role_ids: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, K, C, H, W = x_sources.shape
        if not self.per_role_encoders:
            flat = x_sources.reshape(B * K, C, H, W)
            feats = self.shared_encoder(flat)
            return feats.reshape(B, K, self.feature_dim, feats.shape[-2], feats.shape[-1])

        if role_ids is None:
            role_ids = torch.arange(K, device=x_sources.device).unsqueeze(0).expand(B, K)

        out = None
        for b in range(B):
            for k in range(K):
                if active_mask is not None and not bool(active_mask[b, k]):
                    continue
                rid = int(role_ids[b, k].item())
                f = self.encoders[rid](x_sources[b, k : k + 1])
                if out is None:
                    out = x_sources.new_zeros((B, K, self.feature_dim, f.shape[-2], f.shape[-1]))
                out[b, k] = f[0]
        if out is None:
            raise ValueError("active_mask must retain at least one source")
        return out

    def forward(
        self,
        x_sources: torch.Tensor,
        target_ids: torch.Tensor,
        role_ids: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
        soft_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out_hw = (x_sources.shape[-2], x_sources.shape[-1])
        feats = self.encode_sources(
            x_sources,
            role_ids=role_ids,
            active_mask=None if soft_weights is not None else active_mask,
        )
        mu, var = self.hemis(feats, active_mask=active_mask, soft_weights=soft_weights)
        agg = torch.cat([mu, var], dim=1)
        cond = self.target_embed(target_ids)
        return self.decoder(agg, cond, out_hw=out_hw)

    def forward_subset(
        self,
        sources: Mapping[int, torch.Tensor],
        target_id: int,
    ) -> torch.Tensor:
        if not sources:
            raise ValueError("sources must be non-empty")
        role_list = sorted(sources.keys())
        first = sources[role_list[0]]
        out_hw = (first.shape[-2], first.shape[-1])
        feats = [self.encode_source(sources[r], r) for r in role_list]
        stacked = torch.stack(feats, dim=1)
        mu, var = self.hemis(stacked)
        agg = torch.cat([mu, var], dim=1)
        t_tensor = torch.full((first.shape[0],), int(target_id), dtype=torch.long, device=first.device)
        cond = self.target_embed(t_tensor)
        return self.decoder(agg, cond, out_hw=out_hw)

    def as_subset_generator(
        self,
        role_to_idx: Mapping[Hashable, int],
        target_to_idx: Mapping[Hashable, int] | None = None,
        device: str | torch.device = "cpu",
    ) -> SubsetGenerator:
        t_map = target_to_idx if target_to_idx is not None else role_to_idx
        dev = torch.device(device)
        self.to(dev)
        self.eval()

        def _call(sources: Mapping[Hashable, np.ndarray], target: Hashable) -> np.ndarray:
            with torch.no_grad():
                tensors = {
                    int(role_to_idx[r]): torch.from_numpy(np.asarray(img, dtype=np.float32))[None, None].to(dev)
                    for r, img in sources.items()
                }
                pred = self.forward_subset(tensors, int(t_map[target]))
            return pred[0, 0].detach().cpu().numpy().astype(np.float64)

        return _call
