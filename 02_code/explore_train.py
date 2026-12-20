"""Thí nghiệm phụ trên 800 trang phát triển. Không dùng lúc chạy V2 hoặc test."""
import argparse
import math
import unicodedata
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import fmean

from rapidfuzz.distance import Levenshtein

from evaluate_ar import normalize, read_label, write_csv
from layout_bands import band_finder
from layout_columns import order_columns
from predict import transcribe
from prepare_data import add_data_args, read_splits
from select_layout import DEV, OUT
from validation_cache import DEFAULT_SOURCE, read_val_run


def ar(ref, text):
    return 100 * (1 - Levenshtein.distance(ref, text) / len(ref))


def candidates(regions, uni, bi, total):
    # 12 cách chia khối kết hợp 6 cách xếp cột. Điểm ngôn ngữ chỉ xét biên vùng.
    layouts = [
        {}, dict(min_aspect=.55), dict(min_aspect=.50, start_span=1.2, min_height=14),
        dict(min_aspect=.55, cross_penalty=1), dict(min_aspect=.55, cross_penalty=1.5, min_support=4),
        dict(min_aspect=.65, cross_penalty=3, min_support=4),
        dict(min_aspect=.55, cross_penalty=2.5, min_support=5),
        dict(min_aspect=.55, anchor=.5), dict(min_aspect=.55, anchor=.24),
        dict(min_aspect=.55, cross_penalty=1.75, anchor=.25, min_spacing=3),
        dict(min_aspect=.5, cross_penalty=1, anchor=.25, min_extent=.25, min_spacing=3), None
    ]
    polys = regions["rec_polys"]
    texts = list(map(normalize, regions["rec_texts"]))
    finder = band_finder(polys)
    saved = {}
    for k, overlap in [(.6,.45), (.55,.45), (.65,.25), (.5,.25), (.7,.5), (.6,.65)]:
        for layout in layouts:
            bands = finder(**layout) if layout is not None else [list(range(len(polys)))]
            signature = k, overlap, tuple(map(tuple, bands))
            if signature not in saved:
                seq = []
                for group in bands:
                    ix = order_columns([polys[j] for j in group], column_tolerance=k, max_y_overlap=overlap)
                    seq.extend(texts[group[j]] for j in ix if texts[group[j]])
                pairs = ((a[-1], b[0]) for a, b in zip(seq, seq[1:]))
                score = sum(math.log1p(total*bi[a+b]/(5*(uni[a]+3)*(uni[b]+3))) for a, b in pairs)
                saved[signature] = round(score, 7), "".join(seq)
            yield saved[signature]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    add_data_args(cli, select_split=False)
    cli.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="ZIP hoặc thư mục kết quả Kaggle")
    args = cli.parse_args()
    pages, refs, meta, original = read_val_run(args.source, args.data_root, count=DEV)
    labels = args.data_root / "M5HisDoc_regular/label_textline"
    uni, bi = Counter(), Counter()
    for page in read_splits(args.data_root)["train"]:
        text = normalize(read_label(labels / f"{page}.txt"))
        uni.update(text)
        bi.update(text[j:j+2] for j in range(len(text)-1))

    # Chọn thứ tự bằng điểm nối từ train. Chỉ chấm với nhãn val sau khi đã chọn.
    settings = list(product((12,24,36,72), (0,1,3,5,7,10,15)))
    scores = {param: [] for param in settings}
    for page, regions in pages.items():
        options = list(candidates(regions, uni, bi, uni.total()))
        for size, bias in settings:
            best = max(range(size), key=lambda i: options[i][0] - bias*(i != 0))
            scores[size, bias].append(ar(refs[page], options[best][1]))
    table = [dict(candidates=n, prior=b, dev_ar=fmean(seq)) for (n,b),seq in scores.items()]
    OUT.mkdir(exist_ok=True, parents=True)
    write_csv(OUT/"explore_bigrams.csv", table)
    print("Cặp ký tự", max(table, key=lambda r:r["dev_ar"]))

    # Tách biệt hoàn toàn với bộ chấm. NFKC chỉ tìm cặp biến thể trong thống kê train.
    base = {p:normalize(transcribe(d, "proposed", meta["order"])) for p,d in pages.items()}
    rows = []
    for threshold, minimum in product((1,1.5,2,3), (1,5,10,50,100)):
        pairs = {}
        for x, count in uni.most_common():
            z = unicodedata.normalize("NFKC",x)
            if len(z)==1 and ord(z)>=0x3400 and z!=x and count>threshold*uni[z] and count>=minimum:
                pairs.setdefault(z, x)
        mapping = str.maketrans(pairs)
        values = [ar(refs[p], text.translate(mapping)) for p,text in base.items()]
        rows.append(dict(ratio=threshold, minimum=minimum, pairs=len(pairs), dev_ar=fmean(values),
                         delta_vs_v1=fmean(values)-fmean(float(r["proposed_ar"]) for r in original)))
    write_csv(OUT/"explore_variants.csv", rows)
    print("Biến thể chữ", max(rows, key=lambda r:r["dev_ar"]))


if __name__ == "__main__":
    main()
