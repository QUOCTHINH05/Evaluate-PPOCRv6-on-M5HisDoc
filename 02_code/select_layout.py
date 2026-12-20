"""Quét tham số trên 800 trang đầu val. Không tự ghi đè cấu hình chính thức."""
import argparse
from itertools import product
from pathlib import Path
from statistics import fmean

from rapidfuzz.distance import Levenshtein

from evaluate_ar import normalize, write_csv
from layout_bands import band_finder
from layout_columns import order_columns
from predict import write_json
from prepare_data import PROJECT, add_data_args
from validation_cache import DEFAULT_SOURCE, read_val_run

DEV = 800
OUT = PROJECT / "runs" / "layout_v2"


def grid():
    for span, aspect, height, spacing, penalty in product(
            (0.8, 1.0, 1.2), (0.55, 0.65, 0.75), (12, 16, 19),
            (3, 4, 5.5, 6.5, 7.5, 8.5), (1.5, 2.0, 3.0)):
        yield dict(start_span=span, min_aspect=aspect, min_height=height,
                   min_spacing=spacing, cross_penalty=penalty, min_support=3,
                   min_extent=0.30, anchor=0.35)


def search(pages, refs, bands, columns):
    candidates = list(product(bands, columns))
    scores = [[] for _ in candidates]
    for page, regions in pages.items():
        polys = regions["rec_polys"]
        texts = list(map(normalize, regions["rec_texts"]))
        gt = refs[page]
        detect = band_finder(polys)
        cache = {}
        for j, (split, within) in enumerate(candidates):
            groups = detect(**split)
            key = (tuple(map(tuple, groups)), tuple(sorted(within.items())))
            if key not in cache:
                sequence = []
                for group in groups:
                    ix = order_columns([polys[i] for i in group], **within)
                    sequence.extend(texts[group[i]] for i in ix)
                cache[key] = 100 * (1 - Levenshtein.distance(gt, "".join(sequence)) / len(gt))
            scores[j].append(cache[key])
    results = []
    for (split, within), values in zip(candidates, scores):
        blocks = [fmean(values[i:i+200]) for i in range(0, DEV, 200)]
        results.append({"dev_ar": fmean(values), **split, **within,
                        **{f"block_{j+1}": v for j, v in enumerate(blocks)}})
    return sorted(results, key=lambda r: (-r["dev_ar"], -min(r[f"block_{i}"] for i in range(1, 5))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser, select_split=False)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="ZIP hoặc thư mục kết quả Kaggle")
    args = parser.parse_args()
    pages, refs, _, _ = read_val_run(args.source, args.data_root, count=DEV)
    OUT.mkdir(exist_ok=True, parents=True)
    bands = list(grid())
    c0 = {"column_tolerance": 0.55, "max_y_overlap": 0.45}
    ranking = search(pages, refs, bands, [c0])
    print("Khối tốt nhất", ranking[0], flush=True)
    write_csv(OUT / "dev_bands.csv", ranking)
    best = {k: ranking[0][k] for k in bands[0]}
    cols = [dict(column_tolerance=k, max_y_overlap=z) for k, z in
            product((0.45, 0.5, 0.55, 0.6, 0.65, 0.7), (0.15, 0.25, 0.35, 0.45, 0.55, 0.65))]
    columns = search(pages, refs, [best], cols)
    write_csv(OUT / "dev_columns.csv", columns)
    chosen = {k: columns[0][k] for k in c0}
    write_json(OUT / "candidate.json", dict(algorithm="aligned_graph", bands=best, columns=chosen))
    print("Cột tốt nhất", columns[0])


if __name__ == "__main__":
    main()
