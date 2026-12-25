"""
Unzip class_m5hisdoc.zip and normalize to the expected M5HisDoc root layout.

  python 02_code/scripts/prepare_dataset.py \\
      --zip "data/class_m5hisdoc.zip" \\
      --out "data/M5HisDoc"
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path


REQUIRED_MARKERS = (
    "split_test.txt",
    "M5HisDoc_regular",
    "M5HisDoc_hard",
)


def find_dataset_root(extract_dir: Path) -> Path:
    """Locate the directory that contains split_*.txt and class folders."""
    for marker in ("split_test.txt", "split_train.txt"):
        hits = list(extract_dir.rglob(marker))
        if hits:
            return hits[0].parent
    # Fallback: directory that contains both regular/hard
    for p in extract_dir.rglob("M5HisDoc_regular"):
        if p.is_dir() and (p.parent / "M5HisDoc_hard").is_dir():
            return p.parent
    raise FileNotFoundError(
        f"Could not find M5HisDoc root under {extract_dir}. "
        "Expected split_*.txt and M5HisDoc_regular / M5HisDoc_hard."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keep-extract", action="store_true")
    args = parser.parse_args()

    if not args.zip.exists():
        raise SystemExit(f"Zip not found: {args.zip}")

    extract_tmp = args.out.parent / "_extract_tmp"
    if extract_tmp.exists():
        shutil.rmtree(extract_tmp)
    extract_tmp.mkdir(parents=True)

    print(f"Extracting {args.zip} -> {extract_tmp} (this can take a while)...")
    with zipfile.ZipFile(args.zip, "r") as zf:
        zf.extractall(extract_tmp)

    root = find_dataset_root(extract_tmp)
    print(f"Detected dataset root: {root}")

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(root), str(args.out))

    # Cleanup leftover extract tree if root was nested.
    if extract_tmp.exists() and not args.keep_extract:
        shutil.rmtree(extract_tmp, ignore_errors=True)

    missing = [m for m in REQUIRED_MARKERS if not (args.out / m).exists()]
    if missing:
        print(f"WARNING: missing expected entries: {missing}")
    else:
        print(f"Ready: {args.out}")
        for name in ("split_train.txt", "split_val.txt", "split_test.txt"):
            p = args.out / name
            if p.exists():
                n = sum(1 for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
                print(f"  {name}: {n} ids")


if __name__ == "__main__":
    main()
