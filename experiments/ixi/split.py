"""Extract official archives and reproduce results/ixi/split.json."""

from __future__ import annotations

import hashlib
import re
import shutil
import tarfile
from pathlib import Path

import numpy as np

from .common import MODS, read, save
from .config import data_path, parse_config


def archive_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def assign_splits(by_mod, duplicates, seed):
    complete = sorted(set.intersection(*(set(by_mod[m]) for m in MODS)) - set(duplicates))
    all_ids = set.union(*(set(by_mod[m]) for m in MODS))
    rows = []
    for subject in complete:
        sites = {by_mod[m][subject]["site"] for m in MODS}
        if len(sites) != 1:
            raise ValueError("Site mismatch: " + subject)
        rows.append(
            {
                "subject": subject,
                "site": sites.pop(),
                "files": {m: by_mod[m][subject]["file"] for m in MODS},
            }
        )
    rng = np.random.default_rng(seed)
    # One RNG advances across sites in this exact order.
    for site in ("Guys", "HH", "IOP"):
        site_rows = [row for row in rows if row["site"] == site]
        permutation = rng.permutation(len(site_rows))
        ntrain, nval = 7 * len(permutation) // 10, len(permutation) // 10
        for position, index in enumerate(permutation):
            site_rows[index]["split"] = (
                "train" if position < ntrain else "val" if position < ntrain + nval else "test"
            )
    counts = {
        split: {
            site: sum(row["split"] == split and row["site"] == site for row in rows)
            for site in ("Guys", "HH", "IOP")
        }
        for split in ("train", "val", "test")
    }
    return {
        "seed": seed,
        "subjects": rows,
        "counts": counts,
        "n_complete": len(rows),
        "duplicate_contrast_exclusions": duplicates,
        "missing_contrast": {
            subject: [m for m in MODS if subject not in by_mod[m]]
            for subject in sorted(all_ids)
            if any(subject not in by_mod[m] for m in MODS)
        },
    }


def run(cfg):
    raw = data_path(cfg, "raw")
    raw.mkdir(parents=True, exist_ok=True)
    by_mod, duplicates = {}, {}
    for mod in MODS:
        path = data_path(cfg, "downloads") / cfg["dataset"]["archives"][mod]
        if cfg["dataset"]["verify_archives"]:
            if archive_digest(path) != cfg["dataset"]["sha256"][mod]:
                raise ValueError("Archive checksum mismatch: " + str(path))
        found = {}
        with tarfile.open(path) as archive:
            for member in archive:
                name = Path(member.name).name
                match = re.fullmatch(r"(IXI\d+)-(Guys|HH|IOP)-(\d+)-" + mod + r"\.nii\.gz", name)
                if not member.isfile() or not match:
                    continue
                subject, site, scan = match.groups()
                if subject in found:
                    duplicates.setdefault(subject, {}).setdefault(
                        mod, [found[subject]["file"]]
                    ).append(name)
                destination = raw / name
                if not destination.exists() or destination.stat().st_size != member.size:
                    with archive.extractfile(member) as source, destination.open("wb") as target:
                        shutil.copyfileobj(source, target, 8 << 20)
                found[subject] = {"site": site, "scan": scan, "file": name}
        by_mod[mod] = found
    payload = assign_splits(by_mod, duplicates, cfg["seed"])
    if sum(payload["counts"]["test"].values()) < cfg["dataset"]["minimum_test_subjects"]:
        raise ValueError("Too few complete test subjects")
    path = data_path(cfg, "split")
    if path.exists() and read(path) != payload:
        raise ValueError("Existing split differs; select a separate data root")
    save(path, payload)
    print("Complete subjects:", payload["n_complete"], payload["counts"], flush=True)
    return payload


def main(argv=None):
    cfg, _ = parse_config(__doc__, argv)
    run(cfg)


if __name__ == "__main__":
    main()
