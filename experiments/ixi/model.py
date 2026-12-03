"""MRI-A conv256 / population mean-variance / FiLM128, with three targets."""

from contextlib import nullcontext
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .vendor.encoder import Encoder
from .vendor.decoder import FiLMUNetDecoder
from .config import output_path


class SetSynth(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder(out_ch=256, in_ch=1, use_sam2=False)
        self.combine = nn.Conv2d(512, 256, 1)
        self.tokens = nn.Parameter(torch.randn(3, 128) * 0.02)
        self.decoder = FiLMUNetDecoder(256, 128)

    def forward(self, x, target, present=None):
        # x: B,K,1,H,W; true absence is excluded from population moments.
        b, k, c, h, w = x.shape
        if present is None:
            present = x.new_ones((b, k))
        if not torch.all(present.sum(1) > 0):
            raise ValueError("empty source set")
        f = self.encoder(x.reshape(b * k, c, h, w)).reshape(b, k, 256, h // 4, w // 4)
        weights = present.float()[:, :, None, None, None]
        n = weights.sum(1)
        mean = (f.float() * weights).sum(1) / n
        var = ((f.float() - mean[:, None]).square() * weights).sum(1) / n
        z = self.combine(torch.cat([mean, var], dim=1).to(f.dtype))
        if isinstance(target, int):
            target = torch.full((b,), target, dtype=torch.long, device=x.device)
        return self.decoder(z, self.tokens[target])


def torch_ssim(a, b):
    # Separable Gaussian window; float32 avoids bf16 variance cancellation.
    with torch.autocast(device_type=a.device.type, enabled=False):
        a = a.float()
        b = b.float()
        r = torch.arange(-5, 6, device=a.device, dtype=torch.float32)
        g = torch.exp(-r * r / (2 * 1.5**2))
        g /= g.sum()
        kernel = (g[:, None] * g[None, :])[None, None]
        filt = lambda x: F.conv2d(F.pad(x, (5, 5, 5, 5), mode="reflect"), kernel)
        ma, mb = filt(a), filt(b)
        va, vb = filt(a * a) - ma.square(), filt(b * b) - mb.square()
        cov = filt(a * b) - ma * mb
        return ((2 * ma * mb + 0.0001) * (2 * cov + 0.0009)) / (
            (ma.square() + mb.square() + 0.0001) * (va + vb + 0.0009)
        )


def precision_context(model):
    device = next(model.parameters()).device
    if device.type == "cuda" and getattr(model, "_precision", "bf16") == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def configure_model(model, cfg):
    model._precision = cfg["runtime"]["precision"]
    model._inference_batch = cfg["runtime"]["inference_batch"]
    if model._precision not in ("bf16", "fp32"):
        raise ValueError("precision must be bf16 or fp32")
    device = torch.device(cfg["runtime"]["device"])
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    return model.to(cfg["runtime"]["device"])


def load_model(cfg, checkpoint_path=None):
    path = checkpoint_path if checkpoint_path is not None else output_path(cfg, "checkpoint")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = configure_model(SetSynth(), cfg).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    return model, checkpoint


def predict(model, images, target, batch=8):
    batch = min(batch, getattr(model, "_inference_batch", batch))
    device = next(model.parameters()).device
    out = []
    with torch.inference_mode():
        for start in range(0, len(images), batch):
            x = torch.as_tensor(
                np.array(images[start : start + batch]), device=device, dtype=torch.float32
            )
            if x.ndim == 4:
                x = x[:, :, None]
            with precision_context(model):
                pred = model(x, target)
            out.append(pred[:, 0].float().cpu().numpy())
    return np.concatenate(out)
