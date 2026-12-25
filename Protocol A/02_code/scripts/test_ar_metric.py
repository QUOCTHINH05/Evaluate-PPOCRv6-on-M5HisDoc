"""Smoke test for the guideline AR example and Levenshtein counts."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate_ar import aggregate_ar, ar_from_counts, levenshtein_counts


def main() -> None:
    # Guideline example: N=100, S=3, D=2, I=1 -> AR = 94%
    assert abs(ar_from_counts(100, 3, 2, 1) - 94.0) < 1e-9

    n, s, d, i = levenshtein_counts("abcd", "abxd")
    assert (n, s, d, i) == (4, 1, 0, 0)

    n, s, d, i = levenshtein_counts("abc", "ab")
    assert (n, s, d, i) == (3, 0, 1, 0)

    n, s, d, i = levenshtein_counts("ab", "abc")
    assert (n, s, d, i) == (2, 0, 0, 1)

    ar, *_ = aggregate_ar([("你好世界", "你好世间")])
    # 1 sub in 4 chars -> 75%
    assert abs(ar - 75.0) < 1e-9

    print("All AR metric checks passed.")


if __name__ == "__main__":
    main()
