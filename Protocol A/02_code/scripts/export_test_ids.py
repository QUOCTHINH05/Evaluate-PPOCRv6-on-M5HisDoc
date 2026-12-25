"""Export official test page IDs into 01_data/test_ids.txt."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m5hisdoc-root", type=Path, required=True)
    parser.add_argument("--split-file", default="split_test.txt")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    src = args.m5hisdoc_root / args.split_file
    if not src.exists():
        raise SystemExit(f"Missing {src}")

    ids = []
    for line in src.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ids.append(Path(line).stem)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(ids) + "\n", encoding="utf-8")
    print(f"Wrote {len(ids)} ids to {args.out}")


if __name__ == "__main__":
    main()
