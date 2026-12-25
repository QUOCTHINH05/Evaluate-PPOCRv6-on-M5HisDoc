"""
Shared AR scorer for Protocol A (line-level) and Protocol B (page-level).

AR (%) = 100 * [1 - (S + D + I) / N]
where N = |label|, S/D/I from character-level Levenshtein alignment.

Usage (Protocol A):
  python evaluate_ar.py --manifest ../01_data/manifest_test.jsonl \\
      --pred ../03_predictions/ppocrv6_baseline.jsonl \\
      --out ../04_results/baseline_ar.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def normalize_text(text: str, strip_whitespace: bool = True, strip_newlines: bool = True) -> str:
    if text is None:
        text = ""
    text = str(text)
    if strip_newlines:
        text = text.replace("\r", "").replace("\n", "")
    if strip_whitespace:
        text = "".join(text.split())
    return text


def levenshtein_counts(ref: str, hyp: str) -> Tuple[int, int, int, int]:
    """Return (N, S, D, I) with N = len(ref)."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0, 0, 0, m
    # DP: dp[i][j] = (edits, S, D, I) optimally aligning ref[:i] and hyp[:j]
    # Store only edit distance path counts via backpointers on distance matrix.
    dist = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dist[i][0] = i
    for j in range(1, m + 1):
        dist[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dist[i][j] = min(
                dist[i - 1][j] + 1,  # deletion
                dist[i][j - 1] + 1,  # insertion
                dist[i - 1][j - 1] + cost,  # sub or match
            )
    # Backtrace for S, D, I
    i, j = n, m
    S = D = I = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dist[i][j] == dist[i - 1][j - 1] and ref[i - 1] == hyp[j - 1]:
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and dist[i][j] == dist[i - 1][j - 1] + 1:
            S += 1
            i, j = i - 1, j - 1
        elif i > 0 and dist[i][j] == dist[i - 1][j] + 1:
            D += 1
            i -= 1
        else:
            I += 1
            j -= 1
    return n, S, D, I


def ar_from_counts(n: int, s: int, d: int, i: int) -> float:
    if n == 0:
        return 100.0 if (s + d + i) == 0 else 0.0
    return 100.0 * (1.0 - (s + d + i) / n)


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"Invalid JSONL at {path}:{line_no}: {e}") from e
    return rows


def sample_key(row: dict) -> Tuple[str, str, str]:
    split = str(row.get("split", "")).upper()
    page_id = str(row.get("page_id", ""))
    line_id = str(row.get("line_id", ""))
    return split, page_id, line_id


def aggregate_ar(
    pairs: Iterable[Tuple[str, str]],
    strip_whitespace: bool = True,
    strip_newlines: bool = True,
) -> Tuple[float, int, int, int, int, int]:
    """pairs of (gt, pred). Returns (AR, N, S, D, I, num_samples)."""
    total_n = total_s = total_d = total_i = 0
    num = 0
    for gt, pred in pairs:
        gt_n = normalize_text(gt, strip_whitespace, strip_newlines)
        pred_n = normalize_text(pred, strip_whitespace, strip_newlines)
        n, s, d, i = levenshtein_counts(gt_n, pred_n)
        total_n += n
        total_s += s
        total_d += d
        total_i += i
        num += 1
    return ar_from_counts(total_n, total_s, total_d, total_i), total_n, total_s, total_d, total_i, num


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute character AR for OCR predictions.")
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL with gt_text per sample")
    parser.add_argument("--pred", type=Path, required=True, help="JSONL with pred per sample")
    parser.add_argument("--out", type=Path, required=True, help="CSV summary path")
    parser.add_argument("--keep-whitespace", action="store_true", help="Do not strip whitespace")
    parser.add_argument("--keep-newlines", action="store_true", help="Do not strip newlines")
    parser.add_argument(
        "--level",
        choices=["line", "page"],
        default="line",
        help="line: Protocol A. page: concatenate lines per page then AR (Protocol B helper).",
    )
    args = parser.parse_args()

    strip_ws = not args.keep_whitespace
    strip_nl = not args.keep_newlines

    manifest = {sample_key(r): r for r in load_jsonl(args.manifest)}
    preds = {sample_key(r): r for r in load_jsonl(args.pred)}

    missing = [k for k in manifest if k not in preds]
    extra = [k for k in preds if k not in manifest]
    if missing:
        print(f"WARNING: {len(missing)} manifest samples missing from pred (scored as empty).", file=sys.stderr)
    if extra:
        print(f"WARNING: {len(extra)} pred samples not in manifest (ignored).", file=sys.stderr)

    if args.level == "line":
        by_split: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for key, mrow in manifest.items():
            split, _, _ = key
            prow = preds.get(key, {})
            by_split[split].append((mrow.get("gt_text", ""), prow.get("pred", "")))

        rows_out = []
        for split in sorted(by_split.keys()):
            ar, n, s, d, i, num = aggregate_ar(by_split[split], strip_ws, strip_nl)
            rows_out.append(
                {
                    "split": split,
                    "num_samples": num,
                    "N": n,
                    "S": s,
                    "D": d,
                    "I": i,
                    "AR": f"{ar:.4f}",
                }
            )
            print(f"split={split} samples={num} N={n} S={s} D={d} I={i} AR={ar:.4f}%")
    else:
        # Protocol B helper: group by (split, page_id), concat in line_id order.
        pages: Dict[Tuple[str, str], List[Tuple[str, str, str]]] = defaultdict(list)
        for key, mrow in manifest.items():
            split, page_id, line_id = key
            prow = preds.get(key, {})
            pages[(split, page_id)].append((line_id, mrow.get("gt_text", ""), prow.get("pred", "")))

        by_split_page_ar: Dict[str, List[float]] = defaultdict(list)
        for (split, page_id), items in pages.items():
            items.sort(key=lambda x: int(x[0]) if str(x[0]).isdigit() else x[0])
            gt = "".join(t[1] for t in items)
            pred = "".join(t[2] for t in items)
            ar, *_ = aggregate_ar([(gt, pred)], strip_ws, strip_nl)
            by_split_page_ar[split].append(ar)

        rows_out = []
        for split in sorted(by_split_page_ar.keys()):
            vals = by_split_page_ar[split]
            mean_ar = sum(vals) / len(vals) if vals else 0.0
            rows_out.append(
                {
                    "split": split,
                    "num_samples": len(vals),
                    "N": "",
                    "S": "",
                    "D": "",
                    "I": "",
                    "AR": f"{mean_ar:.4f}",
                }
            )
            print(f"split={split} pages={len(vals)} mean_page_AR={mean_ar:.4f}%")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "num_samples", "N", "S", "D", "I", "AR"])
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
