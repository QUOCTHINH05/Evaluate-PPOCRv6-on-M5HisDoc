"""Build 04_results/comparison.csv from baseline and proposed AR CSVs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_ar_by_split(path: Path) -> dict:
    out = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["split"].upper()] = float(row["AR"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--proposed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ma-h", type=float, default=90.83)
    parser.add_argument("--ma-r", type=float, default=92.10)
    args = parser.parse_args()

    base = read_ar_by_split(args.baseline)
    prop = read_ar_by_split(args.proposed)

    def fmt(v):
        return f"{v:.2f}" if v is not None else ""

    rows = [
        {
            "method": "PP-OCRv6 baseline",
            "source": "Self-run",
            "AR_H": fmt(base.get("H")),
            "AR_R": fmt(base.get("R")),
        },
        {
            "method": "Proposed method",
            "source": "Self-run",
            "AR_H": fmt(prop.get("H")),
            "AR_R": fmt(prop.get("R")),
        },
        {
            "method": "Ma et al. (published reference)",
            "source": "M5HisDoc Table 4",
            "AR_H": fmt(args.ma_h),
            "AR_R": fmt(args.ma_r),
        },
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "source", "AR_H", "AR_R"])
        writer.writeheader()
        writer.writerows(rows)

    if "H" in base and "H" in prop:
        print(f"Delta H (proposed - baseline): {prop['H'] - base['H']:+.2f} pp")
    if "R" in base and "R" in prop:
        print(f"Delta R (proposed - baseline): {prop['R'] - base['R']:+.2f} pp")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
