"""Chấm hoặc kiểm tra ba bản chép đã lưu. Chỉ cần Python, RapidFuzz và nhãn R."""
import argparse
import csv
from pathlib import Path
from statistics import fmean

from check_freeze import text_hash, verify_code
from evaluate_ar import (check_order_only, comparison, rapidfuzz_version, read_label,
                         read_predictions, score_page, verify_metadata, write_csv)
from final_predict import FILES, R2
from predict import digest, read_json
from prepare_data import PROJECT, add_data_args, id_text, selection
from v31_validate import sha


def load_predictions(folder, ids, split):
    """Kiểm tra đủ ID và nguồn dự đoán trước khi mở bất kỳ nhãn nào."""
    v2, r2 = verify_code(), read_json(R2)
    paths = {k: folder / file for k, file in FILES.items()}
    texts = {k: read_predictions(p, ids) for k, p in paths.items()}
    verify_metadata({k: paths[k] for k in ("baseline", "proposed")}, split)
    meta = {k: read_json(p.with_suffix(".meta.json")) for k, p in paths.items()}
    if rapidfuzz_version != v2["rapidfuzz"]:
        raise ValueError("Cần RapidFuzz " + v2["rapidfuzz"])
    for method, info in meta.items():
        if (info["n_pages"] != len(ids) or info["method"] != method or info["split"] != split
                or info["predictions_sha256"] != digest(paths[method])
                or info["checkpoints_sha256"] != v2["checkpoints_sha256"]
                or info["order"] != ("native" if method == "baseline" else v2["order"])
                or info["fine_tuning"] != (method == "r2")):
            raise ValueError(f"Sai cấu hình hoặc nguồn dự đoán {method}")
        for key in ("ocr", "input_sha256"):
            if info[key] != meta["baseline"][key]:
                raise ValueError(f"Khác điều kiện chạy ở {key} của {method}")
    tuned = meta["r2"]
    # Giữ hồ sơ Kaggle gốc của cặp V2. Lượt R2 trên máy khác phải tái tạo đúng cả hai JSONL.
    if ("paired_outputs_sha256" in tuned or tuned["versions"] != meta["baseline"]["versions"]):
        if tuned.get("paired_outputs_sha256") != {k: info["predictions_sha256"] for k, info in meta.items()}:
            raise ValueError("Bản chép của lượt chạy R2 không khớp ba tệp lưu trong dự án")
    if (tuned["r2_export"] != r2["export"] or tuned["r2_lock_sha256"] != text_hash(R2)
            or tuned["remove_proposed"] != ["#"] or tuned["ids_sha256"] != sha(id_text(ids))
            or any("#" in t for t in texts["r2"].values())):
        raise ValueError("Sai checkpoint, tập ID hoặc bộ lọc R2")
    check_order_only(texts)
    return texts


def score(ids, labels, texts, split):
    rows = []
    for page in ids:
        gt = read_label(labels / (page + ".txt"))
        scores = {k: score_page(gt, texts[k][page]) for k in FILES}
        row = {"page_id": page, "n": scores["baseline"]["n"]}
        for method, values in scores.items():
            for field in ("s", "d", "i", "ar"):
                row[f"{method}_{field}"] = values[field]
        row["v2_vs_baseline_pp"] = row["proposed_ar"] - row["baseline_ar"]
        row["r2_vs_v2_pp"] = row["r2_ar"] - row["proposed_ar"]
        rows.append(row)
    table = comparison(rows, split)
    table[1]["method"] = "V2 · PP-OCRv6 + thứ tự đọc"
    avg = fmean(r["r2_ar"] for r in rows)
    delta = avg - fmean(r["baseline_ar"] for r in rows)
    table.insert(2, dict(table[0], method="V3.3 R2 · V2 + nhận dạng tinh chỉnh",
                         ar_percent=f"{avg:.6f}", delta_pp=f"{delta:+.6f}"))
    return {"comparison.csv": table, "per_page.csv": rows}


def check_tables(folder, tables):
    for name, rows in tables.items():
        with (folder / name).open(encoding="utf-8-sig", newline="") as f:
            actual = list(csv.DictReader(f))
        if actual != [{k: str(v) for k, v in row.items()} for row in rows]:
            raise ValueError(f"{folder / name} khác kết quả chấm lại")


def evaluate(root, run, split, limit=None, *, write=False):
    ids, _ = selection(root, split, limit)
    subdir = "validation" if split == "val" and run.resolve() == PROJECT.resolve() else ""
    texts = load_predictions(run / "03_predictions" / subdir, ids, split)
    results = run / "04_results" / subdir
    tables = score(ids, root / "M5HisDoc_regular/label_textline", texts, split)
    if write:
        results.mkdir(parents=True, exist_ok=True)
        for name, rows in tables.items():
            write_csv(results / name, rows)
    check_tables(results, tables)
    return tables, texts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_data_args(cli)
    cli.add_argument("--run-dir", type=Path, default=PROJECT, help="Thư mục chứa 03_predictions")
    cli.add_argument("--write", action="store_true", help="Ghi kết quả. Mặc định chỉ đối chiếu CSV.")
    args = cli.parse_args()
    checked, _ = evaluate(args.data_root, args.run_dir, args.split, args.limit, write=args.write)
    for row in checked["comparison.csv"]:
        print(f'{row["split"]} | {row["method"]} | {row["ar_percent"]}% | {row["source"]}')
    print("Đã đối chiếu đúng bảng tổng hợp và", len(checked["per_page.csv"]), "trang.")
