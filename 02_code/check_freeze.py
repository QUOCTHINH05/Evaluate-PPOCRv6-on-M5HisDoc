"""Kiểm tra mã, cấu hình, checkpoint và kết quả test của lần chạy đã chốt."""
import argparse
import csv
import hashlib
import math
from importlib.metadata import version
from statistics import fmean

from evaluate_ar import check_order_only, read_predictions, verify_metadata
from predict import CONFIGS, get_settings, read_json
from prepare_data import DIGESTS, PREDICTIONS, PROJECT, id_text

CODE = CONFIGS.parent
LOCK = CONFIGS / "frozen.json"
RUNTIME = ("paddleocr", "paddlex", "paddlepaddle-gpu", "numpy", "Pillow", "opencv-contrib-python")
FILES = ("predict.py", "evaluate_ar.py", "prepare_data.py", "reading_order.py",
         "layout_bands.py", "layout_columns.py", "check_freeze.py",
         "configs/ppocrv6.json", "configs/proposed.json", "notebooks/kaggle_gpu_setup.py")


def text_hash(path):
    # Checkout trên Windows có thể đổi LF thành CRLF.
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def verify_code():
    lock = read_json(LOCK)
    expected = lock["files_sha256_lf"]
    if set(expected) != set(FILES):
        raise ValueError("Danh mục mã đã chốt không khớp")
    for name in FILES:
        if text_hash(CODE / name) != expected[name]:
            raise ValueError(f"{name} đã thay đổi so với bản chốt")
    if lock["order"] != read_json(CONFIGS / "proposed.json"):
        raise ValueError("Tham số thứ tự đọc khác bản chốt")
    return lock


def verify_engine(lock, settings):
    for key in ("ocr", "checkpoints_sha256"):
        if lock[key] != settings[key]:
            raise ValueError(f"{key} khác lần chạy validation")
    for name in RUNTIME:
        if settings["versions"].get(name) != lock["versions"][name]:
            raise ValueError(f"Cần {name}=={lock['versions'][name]} để so sánh với validation")


def verify_run(lock, output=PROJECT):
    ids = (output / "01_data/test_ids.txt").read_text(encoding="utf-8-sig").splitlines()
    if hashlib.sha256(id_text(ids).encode()).hexdigest() != DIGESTS["test"]:
        raise ValueError("Sai danh sách test R")
    paths = {k: output / "03_predictions" / v for k, v in PREDICTIONS.items()}
    predictions = {k: read_predictions(p, ids) for k, p in paths.items()}
    verify_metadata(paths, "test")
    check_order_only(predictions)
    for method, path in paths.items():
        meta = read_json(path.with_suffix(".meta.json"))
        verify_engine(lock, meta)
        expected = lock["order"] if method == "proposed" else "native"
        if meta["order"] != expected or meta["n_pages"] != len(ids):
            raise ValueError(f"Sai cấu hình hoặc số trang {method}")
    results = output / "04_results"
    with (results / "per_page.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if [r["page_id"] for r in rows] != ids:
        raise ValueError("Bảng theo trang không khớp ID test")
    with (results / "comparison.csv").open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f))
    for i, method in enumerate(PREDICTIONS):
        score = fmean(float(r[method + "_ar"]) for r in rows)
        if not math.isclose(score, float(table[i]["ar_percent"]), abs_tol=1e-6):
            raise ValueError(f"AR tổng hợp không khớp {method}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check-models", action="store_true")
    cli.add_argument("--verify-run", action="store_true")
    args = cli.parse_args()
    frozen = verify_code()
    if args.check_models:
        if version("rapidfuzz") != frozen["rapidfuzz"]:
            raise ValueError("Phiên bản RapidFuzz không khớp")
        verify_engine(frozen, get_settings(frozen["ocr"]["device"]))
    if args.verify_run:
        verify_run(frozen)
    print("SN14 OK •", frozen["name"], "•", text_hash(LOCK)[:16])
