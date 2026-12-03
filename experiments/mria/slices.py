"""Index prepared contrast/split/patient slices without renormalizing."""
import os
import re
from collections import defaultdict
import numpy as np

SLICE_RE = re.compile(r"slice_(\d+)\.npy$")

def parse_patient_id(filename):
    match = re.search(r"(BraTS-[A-Z]+-\d+-\d+|case\d+)", os.path.basename(filename))
    return match.group(1) if match else None

def _slice_key(path: str):
    m = SLICE_RE.search(path)
    return int(m.group(1)) if m else None

def mod_dir_path(root: str, mod: str, split: str, layout: str='mod_split') -> str:
    if layout == 'mod_split':
        return os.path.join(root, mod, split)
    return os.path.join(root, split, mod)

class SliceIndex:

    def __init__(self, root: str, modalities, split: str=None, layout: str='mod_split', subsample: float=1.0, subsample_seed: int=0):
        self.modalities = list(modalities)
        self.index = defaultdict(dict)
        for mod in self.modalities:
            if split is None:
                mod_dir = os.path.join(root, mod)
            else:
                mod_dir = mod_dir_path(root, mod, split, layout)
            if not os.path.isdir(mod_dir):
                continue
            for fn in os.listdir(mod_dir):
                if not fn.endswith('.npy'):
                    continue
                pid = parse_patient_id(fn)
                k = _slice_key(fn)
                if pid is None or k is None:
                    continue
                self.index[pid, k][mod] = os.path.join(mod_dir, fn)
        self.keys = [k for (k, v) in self.index.items() if len(v) >= 2]
        if subsample and 0.0 < subsample < 1.0:
            self.subsample_subjects(subsample, subsample_seed)

    def subsample_subjects(self, frac: float, seed: int=0):
        pids = sorted({pid for (pid, _k) in self.keys})
        n_keep = max(1, int(round(len(pids) * frac)))
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(pids))
        keep = {pids[int(i)] for i in perm[:n_keep]}
        self.keys = [(pid, k) for (pid, k) in self.keys if pid in keep]
        self.n_subjects = n_keep

    def __len__(self):
        return len(self.keys)

    def available(self, key):
        return sorted(self.index[key].keys())

def load_slice(path):
    a = np.load(path).astype(np.float32)
    if a.ndim == 3:
        a = a.squeeze()
    return a
