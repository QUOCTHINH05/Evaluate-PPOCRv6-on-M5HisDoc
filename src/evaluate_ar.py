import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

SCHEMA_VERSION = "m5-ppocrv6-b0-1.1-polygon-gt"
try:
    from rapidfuzz.distance import Levenshtein
    EDIT_BACKEND = "rapidfuzz"
except ImportError:
    Levenshtein = None
    EDIT_BACKEND = "python_reference"


def canonical_hash(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_ids(path):
    values = [x.strip() for x in Path(path).read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    if not values or len(values) != len(set(values)):
        raise ValueError(f"Danh sách ID rỗng hoặc trùng: {path}")
    for x in values:
        if Path(x).name != x or not all(ch.isalnum() or ch in "_-" for ch in x):
            raise ValueError(f"ID không hợp lệ: {x!r}; cần mã trang, không phải đường dẫn.")
    return values


def resolve_data_root(hint=None, search_base="/kaggle/input"):
    def valid(p):
        return all((p / f"split_{s}.txt").is_file() for s in ("train", "val", "test")) and (
            p / "M5HisDoc_regular/images").is_dir() and (p / "M5HisDoc_regular/label_textline").is_dir()
    if hint:
        p = Path(hint)
        if not valid(p):
            raise ValueError(f"DATA_ROOT_HINT chưa đúng cấu trúc: {p}")
        return p
    matches = sorted({p.parent.resolve() for p in Path(search_base).rglob("split_test.txt") if valid(p.parent)})
    if len(matches) != 1:
        raise ValueError(f"Tìm thấy {len(matches)} gốc M5: {[str(p) for p in matches]}. Điền DATA_ROOT_HINT.")
    return matches[0]


def audit_dataset(root):
    root = Path(root)
    splits = {s: read_ids(root / f"split_{s}.txt") for s in ("train", "val", "test")}
    for s, expected in (("train", 2000), ("val", 1000), ("test", 1000)):
        if len(splits[s]) != expected:
            raise ValueError(f"Split {s}: có {len(splits[s])}, cần {expected}.")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(splits[a]) & set(splits[b]):
            raise ValueError(f"Split giao nhau: {a}, {b}")
    base = root / "M5HisDoc_regular"
    images = {}
    for path in (base / "images").iterdir():
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}:
            if path.stem in images:
                raise ValueError(f"Hai ảnh có cùng mã: {path.stem}")
            images[path.stem] = path
    for s, ids in splits.items():
        missing_images = [x for x in ids if x not in images]
        missing_labels = [x for x in ids if not (base / "label_textline" / f"{x}.txt").is_file()]
        if missing_images or missing_labels:
            raise ValueError(f"{s}: thiếu ảnh {missing_images[:10]}, thiếu nhãn {missing_labels[:10]}")
    return splits, images


def normalize_text(text):
    if not isinstance(text, str):
        raise TypeError("Văn bản phải là str, không phải byte/list/null.")
    return "".join(ch for ch in text if not ch.isspace())


def read_ground_truth(path):
    # M5HisDoc-R: tọa độ polygon có số đỉnh biến thiên; text là trường cuối.
    # Không dùng split(',', 8): polygon > 4 đỉnh sẽ lọt tọa độ vào GT.
    texts = []
    for index, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            coordinate_text, text = line.rsplit(",", 1)
            coordinates = coordinate_text.split(",")
            if len(coordinates) < 8 or len(coordinates) % 2:
                raise ValueError("polygon cần ít nhất 4 điểm và đủ cặp x,y")
            if not all(math.isfinite(float(x)) for x in coordinates):
                raise ValueError("tọa độ không hữu hạn")
        except ValueError as exc:
            raise ValueError(f"Nhãn sai định dạng polygon...,text: {path}, dòng {index}") from exc
        texts.append(text)
    result = "\n".join(texts)  # Giữ thứ tự dòng nhãn; không dùng GT để sort dự đoán.
    if not normalize_text(result):
        raise ValueError(f"Nhãn trang rỗng: {path}")
    return result


def reference_edit_counts(gt, pred):
    # Rolling-row DP. Ties: diagonal, deletion, insertion. Cost và S/D/I tối ưu.
    prev = [(j, 0, 0, j) for j in range(len(pred) + 1)]
    for i, a in enumerate(gt, 1):
        row = [(i, 0, i, 0)]
        for j, b in enumerate(pred, 1):
            c, s, d, ins = prev[j - 1]
            delta = int(a != b)
            diag = (c + delta, s + delta, d, ins)
            c, s, d, ins = prev[j]
            delete = (c + 1, s, d + 1, ins)
            c, s, d, ins = row[j - 1]
            insert = (c + 1, s, d, ins + 1)
            row.append(min((diag, delete, insert), key=lambda v: v[0]))
        prev = row
    _, s, d, ins = prev[-1]
    return s, d, ins


def score_page(gt, pred):
    gt, pred = normalize_text(gt), normalize_text(pred)
    if not gt:
        raise ValueError("Nhãn sau chuẩn hóa rỗng.")
    if Levenshtein is not None:
        counts = {"replace": 0, "delete": 0, "insert": 0}
        for op in Levenshtein.editops(gt, pred):
            counts[op.tag] += 1
        s, d, ins = counts["replace"], counts["delete"], counts["insert"]
        if s + d + ins != Levenshtein.distance(gt, pred):
            raise AssertionError("Editops và distance không thống nhất.")
    else:
        s, d, ins = reference_edit_counts(gt, pred)
    return {"N": len(gt), "S": s, "D": d, "I": ins,
            "AR": 100.0 * (1.0 - (s + d + ins) / len(gt)), "pred_chars": len(pred)}


def extract_prediction(result):
    # Hỗ trợ res.json dict/string và dict trực tiếp; schema khác thì fail rõ.
    payload = result if isinstance(result, dict) else result.json
    if callable(payload):
        payload = payload()
    if isinstance(payload, str):
        payload = json.loads(payload)
    if not isinstance(payload, dict):
        raise TypeError("PaddleOCR không trả JSON object.")
    body = payload.get("res", payload)
    if not isinstance(body, dict) or "rec_texts" not in body:
        raise ValueError("Thiếu rec_texts; đây là lỗi API/schema, không coi là trang rỗng.")
    texts = body["rec_texts"]
    if not isinstance(texts, list) or not all(isinstance(x, str) for x in texts):
        raise TypeError("rec_texts phải là list[str].")
    for key in ("rec_scores", "rec_polys"):
        if key in body and len(body[key]) != len(texts):
            raise ValueError(f"Độ dài {key} khác rec_texts.")
    keep = ("rec_texts", "rec_scores", "rec_polys", "rec_boxes", "dt_polys", "text_det_params",
            "text_rec_score_thresh", "textline_orientation_angles", "model_settings", "input_path")
    def plain(x):
        if isinstance(x, dict):
            return {str(k): plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [plain(v) for v in x]
        if hasattr(x, "tolist"):
            return plain(x.tolist())
        return x
    return "\n".join(texts), {k: plain(body[k]) for k in keep if k in body}


def validate_records(ids, records, run_id=None):
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Expected IDs rỗng hoặc trùng.")
    lookup = {}
    for row in records:
        pid = row["page_id"]
        if pid in lookup:
            raise ValueError(f"Dự đoán trùng ID: {pid}")
        if row.get("status") not in {"ok", "error"} or not isinstance(row.get("text"), str):
            raise ValueError(f"Bản ghi sai schema: {pid}")
        if row["status"] == "error" and row["text"] != "":
            raise ValueError(f"Bản ghi lỗi phải có text rỗng: {pid}")
        if run_id is not None and row.get("run_id") != run_id:
            raise ValueError(f"Khác run_id: {pid}")
        lookup[pid] = row
    if set(lookup) != set(ids):
        raise ValueError(f"Sai tập ID: thiếu {sorted(set(ids)-set(lookup))[:10]}, thừa {sorted(set(lookup)-set(ids))[:10]}")
    return lookup


def load_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(path, records):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def evaluate_records(ids, records, labels_dir, split, official_ids, run_id=None):
    lookup = validate_records(ids, records, run_id)
    rows, examples = [], []
    for pid in ids:
        rec = lookup[pid]
        gt = read_ground_truth(Path(labels_dir) / f"{pid}.txt")
        score = score_page(gt, rec["text"])
        rows.append({"page_id": pid, **score, "status": rec["status"],
                     "seconds": rec.get("seconds", 0.0), "lines_pred": len(rec.get("ocr", {}).get("rec_texts", []))})
        examples.append({"page_id": pid, "gt": gt, "prediction": rec["text"], "AR": score["AR"]})
    failures = sum(r["status"] != "ok" for r in rows)
    total_n = sum(r["N"] for r in rows)
    official = len(ids) == len(official_ids) == 1000 and set(ids) == set(official_ids)
    summary = {
        "protocol": "B", "subset": "R", "split": split, "pages": len(rows),
        "AR_macro_percent": sum(r["AR"] for r in rows) / len(rows),
        "AR_micro_percent_diagnostic_only": 100.0 * (1.0 - sum(r["S"]+r["D"]+r["I"] for r in rows) / total_n),
        "errors": failures, "empty_predictions": sum(not normalize_text(lookup[x]["text"]) for x in ids),
        "full_official_split": official, "eligible_final_test_benchmark": split == "test" and official and not failures,
        "complete_without_runtime_errors": not failures,
        "error_policy": "runtime errors retained as empty prediction; never excluded from denominator",
        "normalization": "remove Unicode whitespace only; no script/punctuation/Unicode normalization",
        "edit_backend": EDIT_BACKEND, "run_id": run_id,
        "prediction_seconds_sum": sum(float(r["seconds"]) for r in rows),
        "mean_prediction_seconds": sum(float(r["seconds"]) for r in rows) / len(rows),
    }
    return rows, summary, examples


def save_evaluation(out_dir, rows, summary, examples):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_page.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(out_dir / "summary.json", summary)
    write_jsonl(out_dir / "page_text_comparison.jsonl", examples)


def import_resume_pages(source, destination, run_id, ids):
    source, destination = Path(source), Path(destination)
    meta = read_json(source / "run_metadata.json")
    if meta.get("run_id") != run_id:
        raise ValueError("Resume không cùng cấu hình/ảnh/checkpoint/phiên bản/GPU. Không trộn các run.")
    destination.mkdir(parents=True, exist_ok=True)
    imported = 0
    for pid in ids:
        old = source / "pages" / f"{pid}.json"
        if not old.exists():
            continue
        row = read_json(old)
        if row.get("run_id") != run_id or row.get("page_id") != pid:
            raise ValueError(f"Bản ghi resume sai danh tính: {old}")
        target = destination / f"{pid}.json"
        if not target.exists() or read_json(target).get("status") != "ok":
            atomic_json(target, row)
            imported += 1
    return imported


if __name__ == "__main__":
    import sys
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Tính lại AR B từ predictions; không cần Paddle/GPU.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-root", required=True)
    args = parser.parse_args()
    run, root = Path(args.run_dir), Path(args.data_root)
    meta = read_json(run / "run_metadata.json")
    split = meta["split"]
    expected = read_ids(run / "01_data/evaluation_ids.txt")
    official = read_ids(root / f"split_{split}.txt")
    rows, summary, examples = evaluate_records(expected,
        load_jsonl(run / "03_predictions/ppocrv6_baseline.jsonl"),
        root / "M5HisDoc_regular/label_textline", split, official, meta["run_id"])
    save_evaluation(run / "04_results", rows, summary, examples)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
