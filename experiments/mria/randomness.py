"""Training seeds and checkpoint RNG state."""
import os
import random
import numpy as np
import torch

def fix_seeds(seed: int=3407, deterministic: bool=True) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
    except Exception:
        pass

def worker_init_fn(worker_id: int) -> None:
    base = int(os.environ.get('PYTHONHASHSEED', '3407'))
    s = base + worker_id
    random.seed(s)
    np.random.seed(s % (2 ** 32 - 1))
def seed_snapshot():
    import random, numpy as np, torch
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())

def seed_restore(s):
    import random, numpy as np, torch
    random.setstate(s['python'])
    np.random.set_state(s['numpy'])
    torch.set_rng_state(s['torch'])
    torch.cuda.set_rng_state_all(s['cuda'])
