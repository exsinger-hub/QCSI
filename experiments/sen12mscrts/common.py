"""Published normalization, input-only cloud evidence, and image metrics."""

import contextlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")
RGB = (3, 2, 1)
SAR_CLIP = ((-25.0, 0.0), (-32.5, 0.0))


def norm_sar(sar_db):
    """sar_db: (2, H, W) dB -> [0, 1]."""
    out = np.empty_like(sar_db, dtype=np.float32)
    for c, (lo, hi) in enumerate(SAR_CLIP):
        out[c] = (np.clip(np.nan_to_num(sar_db[c], nan=lo), lo, hi) - lo) / (hi - lo)
    return out


def _rescale(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def cloud_score(opt):
    """Per-pixel cloud score of Schmitt et al. (2019), computed from the cloudy input only.

    opt: (13, H, W) reflectance in [0, 1]. Returns (H, W) in [0, 1].
    """
    b = {name: opt[i] for i, name in enumerate(BANDS)}
    s = np.ones_like(b["B2"])
    s = np.minimum(s, _rescale(b["B2"], 0.1, 0.5))
    s = np.minimum(s, _rescale(b["B1"], 0.1, 0.3))
    s = np.minimum(s, _rescale(b["B1"] + b["B10"], 0.15, 0.2))
    s = np.minimum(s, _rescale(b["B4"] + b["B3"] + b["B2"], 0.2, 0.8))
    ndmi = (b["B8"] - b["B11"]) / (b["B8"] + b["B11"] + 1e-6)
    s = np.minimum(s, _rescale(ndmi, -0.1, 0.1))
    ndsi = (b["B3"] - b["B11"]) / (b["B3"] + b["B11"] + 1e-6)
    s = np.minimum(s, _rescale(ndsi, 0.8, 0.6))
    return s


def _gauss(win=11, sigma=1.5, device="cpu"):
    g = torch.arange(win, dtype=torch.float32, device=device) - win // 2
    g = torch.exp(-(g**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_map(x, y, data_range=1.0):
    """Per-band SSIM map, x/y: (B, C, H, W). Gaussian 11x11, sigma 1.5 (Wang et al. 2004)."""
    c = x.shape[1]
    w = _gauss(device=x.device).expand(c, 1, 11, 11).to(x.dtype)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mx, my = F.conv2d(x, w, groups=c), F.conv2d(y, w, groups=c)
    sxx = F.conv2d(x * x, w, groups=c) - mx**2
    syy = F.conv2d(y * y, w, groups=c) - my**2
    sxy = F.conv2d(x * y, w, groups=c) - mx * my
    return ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx**2 + my**2 + c1) * (sxx + syy + c2))


def hf_energy(x):
    """Laplacian-of-Gaussian response used for high-frequency error (HFEN-style)."""
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=x.dtype, device=x.device)
    k = k.view(1, 1, 3, 3).expand(x.shape[1], 1, 3, 3)
    blur = F.conv2d(
        x,
        _gauss(5, 1.0, x.device).expand(x.shape[1], 1, 5, 5).to(x.dtype),
        padding=2,
        groups=x.shape[1],
    )
    return F.conv2d(blur, k, padding=1, groups=x.shape[1])


@torch.no_grad()
def metrics(pred, y):
    """Per-sample metrics. pred/y: (B, 13, H, W) in [0, 1]. Returns dict of (B,) tensors."""
    pred = pred.clamp(0, 1).float()
    y = y.float()
    mse = ((pred - y) ** 2).mean((1, 2, 3))
    out = {
        "ssim": ssim_map(pred, y).mean((1, 2, 3)),
        "ssim_rgb": ssim_map(pred[:, list(RGB)], y[:, list(RGB)]).mean((1, 2, 3)),
        "psnr": 10 * torch.log10(1.0 / mse.clamp_min(1e-10)),
        "mae": (pred - y).abs().mean((1, 2, 3)),
    }
    dot = (pred * y).sum(1)
    cos = dot / (pred.norm(dim=1) * y.norm(dim=1)).clamp_min(1e-8)
    out["sam"] = torch.rad2deg(torch.acos(cos.clamp(-1, 1))).mean((1, 2))
    hp, hy = hf_energy(pred), hf_energy(y)
    out["hfen"] = (hp - hy).flatten(1).norm(dim=1) / hy.flatten(1).norm(dim=1).clamp_min(1e-8)
    return out


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def mask_for(code, batch, device):
    return torch.tensor(
        [(code >> i) & 1 for i in range(4)], dtype=torch.float32, device=device
    ).expand(batch, 4)


def sample_masks(batch, device):
    codes = torch.randint(1, 15, (batch,), device=device)
    codes[torch.rand(batch, device=device) < 0.5] = 15
    return ((codes[:, None] >> torch.arange(4, device=device)) & 1).float(), codes


def metrics13(pred, target):
    result = metrics(pred, target)
    result["rmse"] = (pred.float().clamp(0, 1) - target).square().mean((1, 2, 3)).sqrt()
    return result


def autocast(device, precision):
    if precision == "fp32":
        return contextlib.nullcontext()
    if precision != "bf16":
        raise ValueError("precision must be fp32 or bf16")
    return torch.autocast(device.type, dtype=torch.bfloat16)
