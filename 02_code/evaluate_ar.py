"""Chấm hai bản chép toàn trang theo giao thức B của SN14."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from statistics import fmean

from rapidfuzz import __version__ as rapidfuzz_version
from rapidfuzz.distance import Levenshtein

from prepare_data import PREDICTIONS, add_data_args, selection


def normalize(text):
    # Không dùng NFKC. Nhiều chữ Hán tương thích cần giữ đúng mã Unicode.
    return "".join(text.split())


def read_label(path):
    """Mỗi hàng là đa giác có ít nhất 4 đỉnh và trường cuối là văn bản."""
    texts = []
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        coords, _, text = line.rpartition(",")
        try:
            values = [float(x) for x in coords.split(",")]
            if len(values) < 8 or len(values) % 2 or not all(map(math.isfinite, values)):
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"{path}, dòng {i}: cần 2K tọa độ và văn bản, kiểm tra dấu phẩy") from exc
        texts.append(text)
    gt = "\n".join(texts)  # thứ tự do nhãn cung cấp, không sắp lại
    if not normalize(gt):
        raise ValueError(f"{path}: nhãn rỗng, không xác định được AR")
    return gt


def score_page(reference, prediction):
    truth, predicted = normalize(reference), normalize(prediction)
    n = len(truth)
    if not n:
        raise ValueError("Nhãn rỗng sau khi bỏ khoảng trắng")
    edits = Counter(op.tag for op in Levenshtein.editops(truth, predicted))
    s, d, i = edits["replace"], edits["delete"], edits["insert"]
    return {"n": n, "s": s, "d": d, "i": i, "ar": 100 * (1 - (s + d + i) / n)}


def read_predictions(path, ids):
    rows = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            if not (isinstance(row, dict) and isinstance(row.get("page_id"), str)
                    and isinstance(row.get("text"), str)):
                raise ValueError(f"{path}, dòng {line_no}: cần page_id và text kiểu chuỗi")
            page = row["page_id"]
            if page in rows:
                raise ValueError(f"{path}: lặp ID {page}")
            rows[page] = row["text"]
    missing, extra = set(ids) - rows.keys(), rows.keys() - set(ids)
    if missing or extra:
        raise ValueError(f"{path}: thiếu {len(missing)} {sorted(missing)[:3]}, "
                         f"thừa {len(extra)} {sorted(extra)[:3]}")
    return rows


def verify_metadata(paths, split):
    # Có thể chấm lại chỉ từ hai JSONL. Khi kèm metadata thì kiểm tra cả nguồn.
    sidecars = {key: p.with_suffix(".meta.json") for key, p in paths.items()}
    if not any(p.exists() for p in sidecars.values()):
        print("Không có metadata. Chỉ kiểm tra định dạng và ID của hai bản chép.")
        return
    meta = {key: json.loads(p.read_text(encoding="utf-8")) for key, p in sidecars.items()}
    for key, path in paths.items():
        m = meta[key]
        if m["split"] != split or m["method"] != key:
            raise ValueError(f"{path}: sai split hoặc phương pháp")
        if m["predictions_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"{path}: nội dung khác metadata")
    for field in ("ocr", "versions", "checkpoints_sha256", "input_sha256", "n_pages"):
        if meta["baseline"][field] != meta["proposed"][field]:
            raise ValueError(f"Điều kiện chạy hai phương pháp khác nhau ở {field}")


def check_order_only(predictions):
    """Đổi thứ tự không được làm mất, thêm hoặc thay bất kỳ ký tự nào."""
    for page, baseline in predictions["baseline"].items():
        proposed = predictions["proposed"][page]
        if Counter(normalize(baseline)) != Counter(normalize(proposed)):
            raise ValueError(f"{page}: hai bản chép khác cả tập ký tự hoặc số lần xuất hiện")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparison(rows, split):
    if split == "test" and len(rows) != 1000:
        raise ValueError("Giao thức B yêu cầu 1.000 trang test R")
    baseline = fmean(row["baseline_ar"] for row in rows)
    proposed = fmean(row["proposed_ar"] for row in rows)
    info = {"source": "Nhóm tự chạy", "split": f"R-{split}", "n_pages": len(rows)}
    table = [
        {"method": "PP-OCRv6 Medium gốc", **info,
         "ar_percent": f"{baseline:.6f}", "delta_pp": ""},
        {"method": "PP-OCRv6 Medium + thứ tự cột", **info,
         "ar_percent": f"{proposed:.6f}", "delta_pp": f"{proposed - baseline:+.6f}"},
    ]
    if split == "test":
        table.append({"method": "Zhang et al. (2026)", "source": "Bảng 1(a), kết quả công bố",
                      "split": "R-test", "n_pages": 1000, "ar_percent": "94.38", "delta_pp": ""})
    return table


def evaluate(ids, labels, predictions, split, result_dir):
    rows, examples = [], []
    for page in ids:
        gt = read_label(labels / f"{page}.txt")
        texts = {method: values[page] for method, values in predictions.items()}
        row = {"page_id": page, "n": len(normalize(gt))}
        for method, text in texts.items():
            score = score_page(gt, text)
            for key in ("s", "d", "i", "ar"):
                row[f"{method}_{key}"] = score[key]
        row["delta_pp"] = row["proposed_ar"] - row["baseline_ar"]
        rows.append(row)
        examples.append({"page_id": page, "ground_truth": gt, **texts, "delta_pp": row["delta_pp"]})
    table = comparison(rows, split)
    result_dir.mkdir(parents=True, exist_ok=True)
    write_csv(result_dir / "per_page.csv", rows)
    write_csv(result_dir / "comparison.csv", table)
    # Giữ tối đa 3 ca mỗi đầu phân phối ΔAR để phân tích riêng, tránh sao chép toàn bộ nhãn.
    examples.sort(key=lambda e: e["delta_pp"])
    chosen = {e["page_id"]: e for e in examples[:3] + examples[-3:]}
    with (result_dir / "examples.jsonl").open("w", encoding="utf-8") as stream:
        for e in chosen.values():
            stream.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"R-{split} | {len(ids)} trang | RapidFuzz {rapidfuzz_version}")
    print(f"AR gốc {table[0]['ar_percent']}% | đề xuất {table[1]['ar_percent']}% "
          f"| Δ {table[1]['delta_pp']} điểm phần trăm")
    print(result_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    args = parser.parse_args()
    ids, output = selection(args.data_root, args.split, args.limit)
    paths = {m: output / "03_predictions" / name for m, name in PREDICTIONS.items()}
    # Kiểm tra cả hai danh sách trước khi mở nhãn đầu tiên.
    predictions = {m: read_predictions(path, ids) for m, path in paths.items()}
    verify_metadata(paths, args.split)
    check_order_only(predictions)
    labels = args.data_root / "M5HisDoc_regular/label_textline"
    evaluate(ids, labels, predictions, args.split, output / "04_results")


if __name__ == "__main__":
    main()
