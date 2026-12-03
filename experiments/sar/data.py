"""Data preparation, splits, normalization, evidence, and metrics for SAR.

The processed layout is deliberately simple and portable.  ``prepare.py`` creates
one directory per ROI under ``<data_root>/proc`` containing ``sar.npy``
``cloudy.npy`` ``target.npy`` and ``cloud.npy``.  The latter stores the three
per-patch evidence values (input-only cloud score, cloud fraction, and target
reflectance-change fraction).  The arrays and all numerical definitions follow
the original study; see ``results/sar/unet/sar_results.json`` and
``results/sar/transformer/sar_results.json`` for the matching summary schemas.
"""

from __future__ import annotations

import contextlib
import json
import random
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, IterableDataset, get_worker_info

SEASONS = ("spring", "summer", "fall", "winter")
BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")
RGB = (3, 2, 1)
# ``sar`` is the label-informed deletion arm here: the cloudy optical role is
# removed by construction.  ``opt`` is the SAR-deletion sensitivity arm.
SUBSETS = {"keep": (1.0, 1.0), "sar": (1.0, 0.0), "opt": (0.0, 1.0)}
SAR_CLIP = ((-25.0, 0.0), (-32.5, 0.0))
METRICS = ("ssim", "ssim_rgb", "psnr", "mae", "sam", "hfen")
LOWER_BETTER = {"mae", "sam", "hfen"}


def _path(value: str | Path, base: Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (base / p)


def load_config(path: str | Path, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Read YAML and resolve experiment paths relative to the repository cwd.

    Configs use ``data_root`` plus ``source_dir``/``processed_dir`` so that
    ``--data-root`` can relocate a complete dataset without editing YAML.
    ``overrides`` contains only explicitly supplied CLI values.
    """

    import yaml

    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    cfg = yaml.safe_load(config_path.read_text()) or {}
    cfg.setdefault("_config_file", str(config_path))
    cfg.setdefault("_repo_root", str(Path.cwd()))
    for key, value in (overrides or {}).items():
        if value is not None:
            cfg[key] = value
    repo = Path(cfg["_repo_root"])
    data_root = _path(cfg.get("data_root", "data/sen12mscr"), repo)
    cfg["data_root"] = str(data_root)
    source_dir = cfg.get("source_dir", "normalized")
    processed_dir = cfg.get("processed_dir", "proc")
    cfg["source_root"] = str(_path(source_dir, data_root))
    cfg["processed_root"] = str(_path(processed_dir, data_root))
    split_file = cfg.get("split_file", "experiments/sar/splits.json")
    cfg["split_file"] = str(_path(split_file, repo))
    out = cfg.get("out", "runs/sar")
    cfg["out"] = str(_path(out, repo))
    return cfg


def device_from_config(cfg: Mapping[str, Any]) -> torch.device:
    value = str(cfg.get("device", "cuda"))
    if value.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(value)


def autocast_context(device: torch.device, enabled: bool = True):
    """Use the study's CUDA bfloat16 forward path, and a no-op on CPU."""

    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def norm_sar(sar_db: np.ndarray) -> np.ndarray:
    """Convert two SAR dB bands to the DSen2-CR [0, 1] scale."""

    out = np.empty_like(sar_db, dtype=np.float32)
    for c, (lo, hi) in enumerate(SAR_CLIP):
        out[c] = (np.clip(np.nan_to_num(sar_db[c], nan=lo), lo, hi) - lo) / (hi - lo)
    return out


def clip_opt(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0, 10000).astype(np.int16)


def _rescale(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def cloud_score(opt: np.ndarray) -> np.ndarray:
    """Schmitt et al. (2019) cloud score from cloudy optical input only.

    ``opt`` is ``(13, H, W)`` reflectance in [0, 1].  The implementation is
    intentionally the original min-of-six tests, including the NDSI bounds.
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


def compute_cloud_metadata(cloudy_i16: np.ndarray, target_i16: np.ndarray) -> np.ndarray:
    """Return ``(N, 3)`` cloud score, cloud fraction, and change fraction."""

    values = np.zeros((len(cloudy_i16), 3), np.float32)
    for i, (cloudy, target) in enumerate(zip(cloudy_i16, target_i16)):
        cloudy_f = cloudy.astype(np.float32) / 1e4
        score = cloud_score(cloudy_f)
        visible_change = np.abs(cloudy_f[1:4] - target[1:4].astype(np.float32) / 1e4).mean(0)
        values[i] = (score.mean(), (score > 0.2).mean(), (visible_change > 0.05).mean())
    return values


def _gauss(win: int = 11, sigma: float = 1.5, device: str | torch.device = "cpu") -> torch.Tensor:
    g = torch.arange(win, dtype=torch.float32, device=device) - win // 2
    g = torch.exp(-(g**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_map(x: torch.Tensor, y: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Per-band SSIM map (11x11 Gaussian window, sigma 1.5)."""

    if min(x.shape[-2:]) < 11:
        # The real 256x256 protocol never takes this path.  It keeps tiny CPU
        # smoke images usable while retaining the same valid-convolution math.
        pad = 11 - min(x.shape[-2:])
        left, right = pad // 2, pad - pad // 2
        x = F.pad(x, (left, right, left, right), mode="reflect")
        y = F.pad(y, (left, right, left, right), mode="reflect")
    c = x.shape[1]
    w = _gauss(device=x.device).expand(c, 1, 11, 11).to(x.dtype)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mx, my = F.conv2d(x, w, groups=c), F.conv2d(y, w, groups=c)
    sxx = F.conv2d(x * x, w, groups=c) - mx**2
    syy = F.conv2d(y * y, w, groups=c) - my**2
    sxy = F.conv2d(x * y, w, groups=c) - mx * my
    return ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx**2 + my**2 + c1) * (sxx + syy + c2))


def hf_energy(x: torch.Tensor) -> torch.Tensor:
    k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=x.dtype, device=x.device)
    k = k.view(1, 1, 3, 3).expand(x.shape[1], 1, 3, 3)
    blur = F.conv2d(x, _gauss(5, 1.0, x.device).expand(x.shape[1], 1, 5, 5).to(x.dtype),
                    padding=2, groups=x.shape[1])
    return F.conv2d(blur, k, padding=1, groups=x.shape[1])


@torch.no_grad()
def metrics(pred: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-sample six-metric endpoint used by the paper."""

    pred = pred.clamp(0, 1).float()
    y = y.float()
    mse = ((pred - y) ** 2).mean((1, 2, 3))
    out: dict[str, torch.Tensor] = {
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


def read_splits(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def rois_for(split: str, splits: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    if split == "official":
        return list(splits["official"]["train"]), list(splits["official"]["validation"])
    k = int(split.replace("fold", ""))
    held = set(splits["folds"][k])
    train = [r for fold in splits["folds"] for r in fold if r not in held]
    return train, list(splits["official"]["validation"])


def roi_eval_list(split: str, which: str, splits: Mapping[str, Any]) -> list[str]:
    if split == "official":
        return list(splits["official"][which])
    return list(splits["folds"][int(split.replace("fold", ""))])


class Patches(Dataset):
    """Random-access processed patches, matching the original index order."""

    def __init__(self, processed_root: str | Path, rois: list[str], augment: bool,
                 limit: int | None = None, seed: int = 0):
        self.processed_root = Path(processed_root)
        self.rois = rois
        self.index: list[tuple[str, int]] = []
        for roi in rois:
            done = self.processed_root / roi / "done"
            if not done.exists():
                raise FileNotFoundError(f"processed ROI is missing: {roi} ({done})")
            n = int(done.read_text())
            self.index.extend((roi, i) for i in range(n))
        if limit and len(self.index) > limit:
            self.index = random.Random(seed).sample(self.index, limit)
        self.augment = augment
        self.mm: dict[str, list[np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.index)

    def arrays(self, roi: str) -> list[np.ndarray]:
        if roi not in self.mm:
            self.mm[roi] = [np.load(self.processed_root / roi / f"{key}.npy", mmap_mode="r")
                            for key in ("sar", "cloudy", "target")]
        return self.mm[roi]

    def __getitem__(self, j: int):
        roi, i = self.index[j]
        sar, cloudy, target = self.arrays(roi)
        values = [torch.from_numpy(np.array(sar[i], np.float32)),
                  torch.from_numpy(np.array(cloudy[i], np.float32) / 1e4),
                  torch.from_numpy(np.array(target[i], np.float32) / 1e4)]
        if self.augment:
            k = random.randrange(4)
            flip = random.random() < 0.5
            values = [torch.rot90(value, k, (1, 2)) for value in values]
            if flip:
                values = [value.flip(2) for value in values]
        return values[0], values[1], values[2], j


class BlockStream(IterableDataset):
    """HDD-friendly training stream with the original block/shuffle order."""

    def __init__(self, processed_root: str | Path, rois: list[str], block: int = 32,
                 buffer: int = 256, seed: int = 0):
        self.processed_root = Path(processed_root)
        self.blocks: list[tuple[str, int, int]] = []
        for roi in rois:
            n = int((self.processed_root / roi / "done").read_text())
            self.blocks.extend((roi, s, min(s + block, n)) for s in range(0, n, block))
        self.n = sum(e - s for _, s, e in self.blocks)
        self.buffer, self.seed = buffer, seed

    def __len__(self) -> int:
        return self.n

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]:
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = random.Random(self.seed * 1000 + wid)
        mm: dict[str, list[np.ndarray]] = {}
        buf: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        epoch = 0
        while True:
            order = list(self.blocks)
            random.Random(self.seed + epoch).shuffle(order)
            for roi, start, end in order[wid::nw]:
                if roi not in mm:
                    mm[roi] = [np.load(self.processed_root / roi / f"{key}.npy", mmap_mode="r")
                               for key in ("sar", "cloudy", "target")]
                slab = [np.array(array[start:end]) for array in mm[roi]]
                buf.extend((slab[0][i], slab[1][i], slab[2][i]) for i in range(end - start))
                while len(buf) > self.buffer:
                    yield self._emit(buf.pop(rng.randrange(len(buf))), rng)
            epoch += 1

    @staticmethod
    def _emit(item: tuple[np.ndarray, np.ndarray, np.ndarray], rng: random.Random):
        values = [torch.from_numpy(item[0].astype(np.float32)),
                  torch.from_numpy(item[1].astype(np.float32) / 1e4),
                  torch.from_numpy(item[2].astype(np.float32) / 1e4)]
        k, flip = rng.randrange(4), rng.random() < 0.5
        values = [torch.rot90(value, k, (1, 2)) for value in values]
        if flip:
            values = [value.flip(2) for value in values]
        return values[0], values[1], values[2], 0


def sample_masks(batch: int, device: torch.device, fixed: tuple[float, float] | None = None) -> torch.Tensor:
    if fixed is not None:
        return torch.tensor(fixed, dtype=torch.float32, device=device).expand(batch, 2).clone()
    u = torch.rand(batch)
    mask = torch.zeros(batch, 2)
    mask[u < 0.5] = torch.tensor([1.0, 1.0])
    mask[(u >= 0.5) & (u < 0.75)] = torch.tensor([1.0, 0.0])
    mask[u >= 0.75] = torch.tensor([0.0, 1.0])
    return mask.to(device)


def roi_cloud(processed_root: str | Path, roi: str, patch: int) -> np.ndarray:
    path = Path(processed_root) / roi / "cloud.npy"
    if path.exists():
        return np.asarray(np.load(path)[patch], dtype=np.float32)
    arrays = [np.load(Path(processed_root) / roi / f"{key}.npy", mmap_mode="r")
              for key in ("cloudy", "target")]
    return compute_cloud_metadata(arrays[0][patch:patch + 1], arrays[1][patch:patch + 1])[0]

