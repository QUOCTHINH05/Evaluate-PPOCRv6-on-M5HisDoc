"""Dùng cache OCR trên Kaggle, chấm lại toàn bộ validation sau khi khóa quy tắc."""
import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import fmean, median

from check_freeze import LOCK, text_hash, verify_code, verify_engine
from evaluate_ar import (check_order_only, evaluate, normalize, read_predictions,
                         score_page, verify_metadata, write_csv)
from layout_bands import split_bands
from layout_columns import order_columns
from predict import digest, transcribe, write_json, write_text
from prepare_data import PREDICTIONS, PROJECT, add_data_args, id_text
from reading_order import order_indices
from select_layout import DEV, OUT
from validation_cache import DEFAULT_SOURCE, open_source, read_val_run

SCOPES = {"dev_800": slice(0, DEV), "check_200": slice(DEV, None), "val_1000": slice(None)}
STAGES = ("native", "center_x", "columns_v1", "bands_v1", "aligned_only", "graph_only", "v2")


def split_and_read(regions, groups, order):
    polys = regions["rec_polys"]
    texts = regions["rec_texts"]
    return "".join(texts[band[i]] for band in groups
                   for i in order([polys[j] for j in band]))


def upper_bound(ref, pred):
    """Cận trên AR khi chỉ hoán vị, ngay cả khi có thể di chuyển từng chữ."""
    common = (Counter(ref) & Counter(pred)).total()
    return 100 * (1 - (max(len(ref), len(pred)) - common) / len(ref))


def page_record(page, regions, ref, old, config, baseline, proposal):
    polys = regions["rec_polys"]
    groups = split_bands(polys, **config["bands"])
    texts = regions["rec_texts"]

    def center(i):
        x, y = zip(*polys[i])
        return -(min(x) + max(x)), min(y)

    stages = {
        "native": baseline,
        "center_x": "".join(texts[i] for i in sorted(range(len(texts)), key=center)),
        "columns_v1": transcribe(regions, "proposed", {**old, "band_gap_factor": None}),
        "bands_v1": transcribe(regions, "proposed", old),
        "aligned_only": split_and_read(regions, groups, order_indices),
        "graph_only": split_and_read(regions, [range(len(polys))],
                                     lambda ps: order_columns(ps, **config["columns"])),
        "v2": proposal,
    }
    pred = normalize(proposal)
    scores = {k: score_page(ref, t) for k, t in stages.items()}
    ceiling = upper_bound(ref, pred)
    if any(s["ar"] > ceiling + 1e-9 for s in scores.values()):
        raise ValueError(f"{page} vượt cận hoán vị ký tự")
    return {
        "page_id": page, "n": len(ref), "pred_chars": len(pred),
        "pred_regions": len(polys), "bands_v2": len(groups),
        **{k: scores[k]["ar"] for k in STAGES},
        "delta_vs_v1": scores["v2"]["ar"] - scores["bands_v1"]["ar"],
        "delta_vs_native": scores["v2"]["ar"] - scores["native"]["ar"],
        "max_reorder_ar": ceiling, "gap_to_bound": ceiling - scores["v2"]["ar"],
        "gt_nonbmp": sum(ord(c) > 65535 for c in ref),
        "pred_nonbmp": sum(ord(c) > 65535 for c in pred),
        **{m + "_" + k: scores[m][k] for m in ("bands_v1", "v2") for k in ("s", "d", "i")},
    }


def summarize(rows):
    total = sum(r["n"] for r in rows)
    return {
        "pages": len(rows), "gt_chars": total, "pred_chars": sum(r["pred_chars"] for r in rows),
        "empty": sum(not r["pred_chars"] for r in rows),
        "gt_nonbmp": sum(r["gt_nonbmp"] for r in rows),
        "pred_nonbmp": sum(r["pred_nonbmp"] for r in rows),
        "multi_band": sum(r["bands_v2"] > 1 for r in rows),
        "pred_below_80pct": sum(r["pred_chars"] < .8 * r["n"] for r in rows),
        "pred_above_120pct": sum(r["pred_chars"] > 1.2 * r["n"] for r in rows),
        "ar_mean": {s: fmean(r[s] for r in rows) for s in (*STAGES, "max_reorder_ar")},
        "ar_median": {s: median(r[s] for r in rows) for s in ("native", "bands_v1", "v2")},
        "edits": {s: [sum(r[f"{s}_{k}"] for r in rows) for k in ("s", "d", "i")]
                  for s in ("bands_v1", "v2")},
        "below_25": {s: sum(r[s] < 25 for r in rows) for s in ("bands_v1", "v2")},
        "at_least_90": {s: sum(r[s] >= 90 for r in rows) for s in ("bands_v1", "v2")},
    }


def paired(rows, field):
    values = [r[field] for r in rows]
    rng = random.Random(14)
    samples = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(2000))
    return {
        "mean_pp": fmean(values), "better": sum(x > 0 for x in values),
        "equal": values.count(0), "worse": sum(x < 0 for x in values),
        "bootstrap_95_pp": [samples[49], samples[1949]],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    add_data_args(cli, select_split=False)
    cli.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="ZIP hoặc thư mục kết quả Kaggle")
    args = cli.parse_args()
    frozen = verify_code()
    pages, refs, meta, original = read_val_run(args.source, args.data_root, verify_images=True)
    verify_engine(frozen, meta)
    if hashlib.sha256(id_text(list(pages)[:DEV]).encode()).hexdigest() != frozen["dev_ids_sha256"]:
        raise ValueError("Sai danh sách 800 trang chọn cấu hình")
    config = frozen["order"]
    out = OUT / "val_all"
    dataset = list(pages)
    files = {k: out / "03_predictions" / filename for k, filename in PREDICTIONS.items()}
    for name, file in files.items():
        items = [{"page_id": p, "text": transcribe(d, name, config)} for p, d in pages.items()]
        write_text(file, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items))
        write_json(file.with_suffix(".meta.json"), {
            **meta, "method": name, "order": "native" if name == "baseline" else config,
            "predictions_sha256": digest(file), "replayed_from": "Kaggle validation OCR cache",
            "postprocess_lock_sha256": text_hash(LOCK),
        })
    with open_source(args.source) as source:
        previous = source / "runs/val_all/03_predictions" / files["baseline"].name
        if digest(files["baseline"]) != digest(previous):
            raise ValueError("JSONL gốc đã thay đổi")
    preds = {k: read_predictions(path, dataset) for k, path in files.items()}
    verify_metadata(files, "val")
    check_order_only(preds)
    result_dir = out / "04_results"
    evaluate(dataset, args.data_root / "M5HisDoc_regular/label_textline", preds, "val", result_dir)
    rows = [page_record(p, pages[p], refs[p], meta["order"], config, preds["baseline"][p],
                        preds["proposed"][p]) for p in dataset]
    for old, row in zip(original, rows):
        if abs(float(old["proposed_ar"]) - row["bands_v1"]) > 1e-8:
            raise ValueError("Điểm cũ không khớp")
    write_csv(OUT / "diagnostics.csv", rows)
    summary = {"frozen_sha256": text_hash(LOCK), "input_sha256": meta["input_sha256"],
               "gpu_ocr_seconds": meta["ocr_seconds_excluding_init"]}
    for name, scope in SCOPES.items():
        subset = rows[scope]
        info = summarize(subset)
        for field in ("delta_vs_v1", "delta_vs_native"):
            info[field] = paired(subset, field)
        summary[name] = info
        print(name, info["ar_mean"], info["delta_vs_v1"])
    if not math.isclose(frozen["dev_ar"], summary["dev_800"]["ar_mean"]["v2"], abs_tol=1e-8):
        raise ValueError("Không tái tạo được điểm chọn cấu hình")
    write_json(OUT / "summary.json", summary)
    write_csv(OUT / "ablation.csv", [
        {"method": m, **{s: summary[s]["ar_mean"][m] for s in SCOPES}} for m in STAGES
    ])


if __name__ == "__main__":
    main()
