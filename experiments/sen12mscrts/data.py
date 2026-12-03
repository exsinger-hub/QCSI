"""ROI-safe patches and the original rank/worker-disjoint training stream."""

import hashlib
import json
import random
from functools import lru_cache

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from .config import path, splits


def index_for(cfg, split, cap=None):
    index = []
    for roi in splits(cfg)[split]:
        records = json.loads((path(cfg, "prepared") / roi / "manifest.json").read_text())[
            "included"
        ]
        records = sorted(records, key=lambda row: row["patch"])
        if not records:
            raise ValueError(f"No eligible patches for {roi}")
        if cap:
            records = sorted(
                records,
                key=lambda row: hashlib.sha256(
                    f'{cfg["seed"]}|{roi}|{row["patch"]}'.encode()
                ).hexdigest(),
            )[:cap]
        index.extend(records)
    return index


@lru_cache(maxsize=32)
def packed_index(root, roi):
    metadata = json.loads((root / roi / "packed.json").read_text())
    if metadata["format"] != "normalized_fp32_memmap_shards_v1":
        raise ValueError("Unsupported prepared data format")
    result = {}
    for shard in metadata["shards"]:
        for i, patch in enumerate(shard["patches"]):
            if patch in result:
                raise ValueError(f"Duplicate patch: {roi}/{patch}")
            result[patch] = (root / roi / shard["file"], i)
    return result


@lru_cache(maxsize=8)
def mapped_shard(filename):
    return np.load(filename, mmap_mode="r", allow_pickle=False)


def read_item(root, record):
    filename, i = packed_index(root, record["roi"])[record["patch"]]
    value = np.array(mapped_shard(filename)[i], copy=True)
    height, width = value.shape[-2:]
    return value[:2], value[2:41].reshape(3, 13, height, width), value[41:]


class Patches(Dataset):
    def __init__(self, cfg, split, cap=None):
        self.root = path(cfg, "prepared").resolve()
        self.index = index_for(cfg, split, cap)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        return (*[torch.from_numpy(a) for a in read_item(self.root, self.index[i])], i)


class BlockStream(IterableDataset):
    def __init__(self, cfg, rank=0, world=1):
        self.root = path(cfg, "prepared").resolve()
        self.index = index_for(cfg, "train")
        block = cfg["train"]["block_size"]
        self.blocks = [self.index[i : i + block] for i in range(0, len(self.index), block)]
        self.rank, self.world = rank, world
        self.buffer = cfg["train"]["shuffle_buffer"]
        self.seed = cfg["seed"]

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        worker_id = self.rank * nw + wid
        rng = random.Random(self.seed + worker_id * 10000)
        epoch = 0
        while True:
            order = list(self.blocks)
            random.Random(self.seed + epoch).shuffle(order)
            blocks = order[worker_id :: nw * self.world]
            if not blocks:
                raise ValueError("Too many workers for available training blocks")
            buf = []
            for block in blocks:
                buf.extend(read_item(self.root, rec) for rec in block)
                while len(buf) > self.buffer:
                    yield self.emit(buf.pop(rng.randrange(len(buf))), rng)
            # Drain every epoch: retaining this buffer changes the sample stream.
            while buf:
                yield self.emit(buf.pop(rng.randrange(len(buf))), rng)
            epoch += 1

    @staticmethod
    def emit(item, rng):
        k, flip = rng.randrange(4), rng.random() < 0.5
        tensors = [torch.rot90(torch.from_numpy(a), k, (-2, -1)) for a in item]
        if flip:
            tensors = [a.flip(-1) for a in tensors]
        return (*tensors, 0)
