"""Download official archives, check SHA-512, and extract selected native TIFFs."""

import gzip
import hashlib
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

from .config import load, parser, path, splits


def checksum_list(filename):
    return {
        Path(line.split()[1].lstrip("*")).name: line.split()[0]
        for line in filename.read_text().splitlines()
        if line.strip()
    }


def verify(filename, expected):
    digest = hashlib.sha512()
    with filename.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Official SHA-512 mismatch: {filename.name}")


def download(url, destination, timeout):
    """Continue a partial HTTP transfer; never interpret an ignored range as data."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    partial = destination.with_suffix(destination.suffix + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if offset:
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
                f"bytes {offset}-"
            ):
                raise RuntimeError("Server did not honor the partial download range")
        remaining = response.headers.get("Content-Length")
        with partial.open("ab" if offset else "wb") as target:
            shutil.copyfileobj(response, target, 1024 * 1024)
        if remaining is not None and partial.stat().st_size != offset + int(remaining):
            raise RuntimeError("Truncated download; rerun to continue the partial file")
    partial.replace(destination)


def extract(archive, destination, wanted, sensor):
    """Keep selected ROIs, all optical dates, and only SAR date 0; verify gzip EOF."""
    destination = destination.resolve()
    counts = {}
    with gzip.open(archive, "rb") as compressed, tarfile.open(fileobj=compressed, mode="r|") as tar:
        for member in tar:
            p = PurePosixPath(member.name)
            if p.is_absolute() or ".." in p.parts or "\\" in member.name:
                raise ValueError(f"Unsafe archive member: {member.name}")
            if not member.isfile():
                continue
            indices = [i for i, s in enumerate(p.parts) if re.fullmatch(r"ROIs\d+", s)]
            if not indices:
                continue
            parts = p.parts[indices[0] :]
            if len(parts) != 5:
                continue
            roi = "/".join(parts[:2])
            if roi not in wanted or parts[2].lower() != sensor:
                continue
            if sensor == "s1" and parts[3] != "0":
                continue
            # Normalize directory spelling across archive variants only.
            target = destination.joinpath(*parts[:2], sensor.upper(), *parts[3:]).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("Archive member escapes the output directory")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".tif.partial")
            with tar.extractfile(member) as source, temporary.open("wb") as output:
                shutil.copyfileobj(source, output, 1024 * 1024)
            if temporary.stat().st_size != member.size:
                raise ValueError(f"Truncated archive member: {member.name}")
            temporary.replace(target)
            counts[roi] = counts.get(roi, 0) + 1
        # tar can end before gzip; consuming the tail also checks gzip CRC.
        while compressed.read(1024 * 1024):
            pass
    return counts


def main(argv=None):
    ap = parser(__doc__)
    ap.add_argument(
        "--split",
        choices=("train", "test", "all"),
        default="all",
        help="The train archives contain both training and validation ROIs",
    )
    ap.add_argument("--region", help="Restrict to one configured archive region")
    ap.add_argument(
        "--offline", action="store_true", help="Verify and extract existing archives only"
    )
    args = ap.parse_args(argv)
    cfg = load(args)
    selected = splits(cfg)
    regions = cfg["download"]["regions"]
    if args.region:
        if args.region not in regions:
            raise ValueError("Region is not in the configured archive list")
        regions = [args.region]
    for split in (("train", "test") if args.split == "all" else (args.split,)):
        checksums = checksum_list(path(cfg, f"{split}_checksums"))
        wanted = set(selected["test"] if split == "test" else selected["train"] + selected["val"])
        for region in regions:
            for sensor in cfg["download"]["sensors"]:
                name = f"{sensor}_{region}" + ("_test" if split == "test" else "") + ".tar.gz"
                if name not in checksums:
                    raise ValueError(f"Archive missing from official checksums: {name}")
                archive = path(cfg, "archives") / name
                if not args.offline:
                    url = cfg["download"][f"{split}_url"].format(name=name)
                    download(url, archive, cfg["download"]["timeout"])
                verify(archive, checksums[name])
                counts = extract(archive, path(cfg, "raw"), wanted, sensor)
                print(f"{name}: extracted {sum(counts.values())} files", flush=True)


if __name__ == "__main__":
    main()
