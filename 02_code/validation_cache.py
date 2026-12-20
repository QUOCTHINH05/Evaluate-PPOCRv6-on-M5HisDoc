"""Nạp cache của một lần chạy validation bất biến, kiểm tra nguồn và chấm lại."""
import csv
import hashlib
import json
import zipfile
from contextlib import contextmanager
from pathlib import Path

from evaluate_ar import (check_order_only, normalize, read_label, read_predictions,
                         score_page, verify_metadata)
from predict import digest, extract_regions, read_json, transcribe
from prepare_data import PROJECT, PREDICTIONS, read_splits

DEFAULT_SOURCE = PROJECT / "01_data" / "SN14_validation_results.zip"


class _Member(zipfile.Path):
    """Cho phép bộ chấm tìm metadata cạnh JSONL trong ZIP mà không giải nén."""

    def with_suffix(self, suffix):
        return self.parent / (self.stem + suffix)


@contextmanager
def open_source(source):
    source = Path(source)
    if source.is_dir():
        yield source
        return
    if not source.is_file():
        raise FileNotFoundError(f"Thiếu {source}. Dùng ZIP của notebook 03 hoặc --source <thư mục Kaggle>.")
    with zipfile.ZipFile(source) as archive:
        yield _Member(archive)


def read_val_run(source, data_root, *, count=1000, verify_images=False):
    with open_source(source) as folder:
        return _read_run(folder, data_root, count, verify_images)


def _read_run(source, data_root, count, verify_images):
    ids = read_splits(data_root)["val"]
    if (source / "01_data/val_ids.txt").read_text(encoding="utf-8-sig").splitlines() != ids:
        raise ValueError("Sai danh sách hoặc thứ tự trang val")
    run = source / "runs/val_all"
    files = {k: run / "03_predictions" / name for k, name in PREDICTIONS.items()}
    previous = {k: read_predictions(path, ids) for k, path in files.items()}
    verify_metadata(files, "val")
    check_order_only(previous)
    meta = read_json(files["proposed"].with_suffix(".meta.json"))
    if meta["n_pages"] != len(ids):
        raise ValueError("Sai số trang trong metadata")
    settings = {k: meta[k] for k in ("ocr", "versions", "checkpoints_sha256")}
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    folder = source / "runs/ocr_cache" / key
    paths = {}
    for path in folder.iterdir():
        if not path.name.endswith(".json"):
            continue
        page_id, _, sha = path.stem.rpartition("_")
        if page_id in paths or len(sha) != 64:
            raise ValueError(f"Trùng ID hoặc sai tên tệp cache {path}")
        paths[page_id] = path
    if set(paths) != set(ids):
        raise ValueError(f"Cần một tệp cache cho mỗi trang của val tại {folder}")
    input_hash = hashlib.sha256("".join(paths[p].stem[-64:] for p in ids).encode()).hexdigest()
    if input_hash != meta["input_sha256"]:
        raise ValueError("Danh sách ảnh trong cache không khớp metadata")
    with (run / "04_results/per_page.csv").open(encoding="utf-8-sig") as f:
        original = list(csv.DictReader(f))
    if [row["page_id"] for row in original] != ids:
        raise ValueError("Sai thứ tự hoặc thiếu mã trang trong per_page.csv")
    pages, refs = {}, {}
    for page_id, row in zip(ids[:count], original):
        cached = read_json(paths[page_id])
        if cached["image_sha256"] != paths[page_id].stem[-64:]:
            raise ValueError(f"{page_id} có SHA-256 trong JSON khác tên tệp")
        if verify_images:
            path = data_root / "M5HisDoc_regular/images" / f"{page_id}.jpg"
            if digest(path) != cached["image_sha256"]:
                raise ValueError(f"{page_id} khác ảnh đã chạy OCR trên Kaggle")
        regions = extract_regions(cached)
        pages[page_id] = regions
        gt = read_label(data_root / "M5HisDoc_regular/label_textline" / f"{page_id}.txt")
        refs[page_id] = normalize(gt)
        for method in PREDICTIONS:
            text = transcribe(regions, method, meta["order"])
            if text != previous[method][page_id]:
                raise ValueError(f"{page_id} không tái tạo được bản {method} từ cache")
            result = score_page(gt, text)
            if result["n"] != int(row["n"]) or any(
                    abs(float(row[f"{method}_{k}"]) - result[k]) > 1e-8 for k in ("s", "d", "i", "ar")):
                raise ValueError(f"{page_id} không tái tạo được điểm {method}")
    return pages, refs, meta, original[:count]
