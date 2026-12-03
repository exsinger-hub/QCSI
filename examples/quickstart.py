"""Five-minute tour of the library on a toy generator (CPU, no data, no training).

    python examples/quickstart.py

1. Corrupt one source of a three-source case in two different ways.
2. Measure the signed utility of deleting each source (needs the target).
3. Split the corrupted source's utility into harm and clean information value.
4. Estimate the same utilities without the target, with LSO.
"""
import numpy as np

import lso
from lso import corruptions
from lso.toy import ToyGenerator, make_case

G = ToyGenerator()                       # G(sources: dict[role, image], target_role) -> image
sources, target = make_case(roles=("a", "b", "c"), target="d", seed=7)

cases = {
    "mild noise on b (s=0.25)": ("b", corruptions.apply_visible(sources["b"], "noise", 0.25, np.random.default_rng(0))),
    "subject swap on b": ("b", corruptions.subject_swap(sources["b"], make_case(seed=8)[0]["b"])),
}

for name, (bad_role, bad_image) in cases.items():
    observed = dict(sources, **{bad_role: bad_image})
    U = lso.leave_one_out_utility(G, observed, "d", target)          # uses the held-out target
    dec = lso.harm_information(G, observed, sources[bad_role], bad_role, "d", target)
    U_hat = lso.lso_scores(G, observed)                               # target-free
    print(f"\n== {name}")
    print("  source  U (true)   U_hat (LSO)  decision")
    for r in observed:
        print(f"  {r:>6}  {U[r]:+.4f}    {U_hat[r]:+.4f}      {lso.classify(U[r])}")
    print(f"  corrupted source: U = H - V = {dec.H:+.4f} - {dec.V:+.4f} = {dec.U:+.4f} "
          f"-> deletion {'helps' if dec.deletion_helps else 'hurts'}")
