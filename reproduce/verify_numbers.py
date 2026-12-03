"""Check that every number bound to a result file in the paper matches results/.

    python -m reproduce.verify_numbers            # summary per table
    python -m reproduce.verify_numbers --list     # every number with its source

reproduce/paper_numbers.json lists, for each number printed in the paper's tables
and text, the result file, the JSON pointer and the value that was printed.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def resolve(doc, pointer: str):
    node = doc
    for part in pointer.strip("/").split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    entries = json.loads((ROOT / "reproduce/paper_numbers.json").read_text(encoding="utf-8"))
    cache, groups, bad = {}, defaultdict(lambda: [0, 0]), []
    for e in entries:
        doc = cache.setdefault(e["file"], json.loads((ROOT / "results" / e["file"]).read_text(encoding="utf-8")))
        try:
            got = float(resolve(doc, e["pointer"]))
            ok = math.isclose(got, float(e["value"]), rel_tol=1e-9, abs_tol=1e-12)
        except (KeyError, IndexError, TypeError, ValueError):
            got, ok = None, False
        group = " ".join(e["context"].split()[:2])
        groups[group][0] += 1
        groups[group][1] += ok
        if not ok:
            bad.append((e, got))
        if args.list:
            print(f"{'ok ' if ok else 'BAD'} {e['context']:<60} {e['display']:>10}  results/{e['file']}#{e['pointer']}")
    print(f"{'group':<40} numbers  matched")
    for g in sorted(groups):
        n, k = groups[g]
        print(f"{g:<40} {n:>7}  {k:>7}")
    print(f"\n{len(entries) - len(bad)}/{len(entries)} paper numbers match results/")
    for e, got in bad[:20]:
        print("  mismatch:", e["context"], e["file"], e["pointer"], e["value"], got)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
