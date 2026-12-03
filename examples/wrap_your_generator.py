"""How to plug your own flexible-subset generator into the library.

The library only needs a callable ``G(sources, target) -> image``:
``sources`` maps role names to 2-D numpy images in [0, 1] (only the retained
roles), ``target`` is the role to reconstruct. Wrap your model once and every
tool (utilities, decomposition, LSO, evidence) works unchanged.

    python examples/wrap_your_generator.py      # runs with a stand-in network
"""
from __future__ import annotations

import numpy as np
import torch

import lso

ROLES = ["t1n", "t1c", "t2w", "t2f"]


class TorchSubsetGenerator:
    """Adapter for a network that takes all role slots plus an availability mask.

    Adjust ``__call__`` to your model's interface; the common patterns are
    (a) zero-filled slots + mask (shown here), (b) a variable-length set of
    (image, role-embedding) tokens, (c) one model per subset.
    """

    def __init__(self, model: torch.nn.Module, roles=ROLES, device: str = "cpu"):
        self.model, self.roles, self.device = model.eval().to(device), list(roles), device

    @torch.no_grad()
    def __call__(self, sources: dict, target: str) -> np.ndarray:
        h, w = next(iter(sources.values())).shape
        x = torch.zeros(1, len(self.roles), h, w, device=self.device)
        mask = torch.zeros(1, len(self.roles), device=self.device)
        for r, img in sources.items():
            i = self.roles.index(r)
            x[0, i] = torch.as_tensor(img, dtype=torch.float32, device=self.device)
            mask[0, i] = 1
        t = torch.tensor([self.roles.index(target)], device=self.device)
        y = self.model(x, mask, t)
        return y[0, 0].clamp(0, 1).cpu().numpy()


class StandIn(torch.nn.Module):
    """Mean of the available slots: replace with your trained network."""

    def forward(self, x, mask, target):
        return (x * mask[:, :, None, None]).sum(1, keepdim=True) / mask.sum(1).clamp(min=1)[:, None, None, None]


if __name__ == "__main__":
    G = TorchSubsetGenerator(StandIn())
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:96, :96]
    brain = ((yy - 48) ** 2 + (xx - 48) ** 2 < 40 ** 2).astype(np.float32)
    case = {r: brain * (0.3 + 0.1 * k + 0.05 * rng.random((96, 96))) for k, r in enumerate(ROLES)}
    observed = {r: case[r] for r in ["t1n", "t1c", "t2f"]}
    print("U   :", lso.leave_one_out_utility(G, observed, "t2w", case["t2w"]))
    print("LSO :", lso.lso_scores(G, observed))
