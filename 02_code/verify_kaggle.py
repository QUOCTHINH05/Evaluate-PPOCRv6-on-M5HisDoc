"""Đối chiếu các tệp đã nộp với manifest, log GPU và thống kê của notebook 08."""
import hashlib
import json
import re
from datetime import datetime

from check_freeze import text_hash, verify_code, verify_engine, verify_run
from final_predict import FILES, check_export
from final_score import load_predictions
from kaggle_evidence import MODEL, summary
from predict import digest, read_json
from prepare_data import PROJECT


def verify():
    evidence = PROJECT / "04_results/kaggle"
    manifest = read_json(evidence / "manifest.json")
    info = read_json(PROJECT / "04_results/summary.json")
    sources = {}
    for name, expected in manifest.items():
        path = (evidence if name.startswith("logs/") else PROJECT) / name
        if name.startswith("02_code/"):
            # Notebook 08 nhúng mã dưới dạng văn bản với xuống dòng LF.
            sources[name.removeprefix("02_code/")] = path.read_text(encoding="utf-8")
            actual = text_hash(path)
        else:
            actual = digest(path)
        if actual != expected:
            raise ValueError(f"SHA-256 khác gói Kaggle ở {name}")
    source = json.dumps(sources, ensure_ascii=False, sort_keys=True)
    if hashlib.sha256(source.encode()).hexdigest() != info["source_sha256"]:
        raise ValueError("Mã nguồn khác bản nhúng trong phiên Kaggle")

    lock = verify_code()
    verify_run(lock)
    check_export(MODEL)
    ids = (PROJECT / "01_data/test_ids.txt").read_text(encoding="utf-8").splitlines()
    log = (evidence / "logs/predict-01.log").read_text(encoding="utf-8")
    pages = re.findall(r"^\[(\d+)/1000\] (image_\d+) ", log, re.MULTILINE)
    if pages != [(str(n), page) for n, page in enumerate(ids, 1)]:
        raise ValueError("Nhật ký OCR thiếu trang hoặc sai thứ tự")
    seconds = (datetime.fromisoformat(info["prediction_finished_utc"]) -
               datetime.fromisoformat(info["prediction_started_utc"])).total_seconds()
    if (info["attempt"] != 1 or info["cached_before_attempt"] != 0
            or abs(seconds - info["last_attempt_seconds"]) > 1
            or info["gpu"] != (evidence / "logs/gpu-info.log").read_text(encoding="utf-8").strip()
            or "SN14 GPU OK" not in (evidence / "logs/gpu-check.log").read_text(encoding="utf-8")):
        raise ValueError("Thông tin phiên không khớp nhật ký GPU hoặc thời gian chạy")
    for name in FILES.values():
        meta = read_json((PROJECT / "03_predictions" / name).with_suffix(".meta.json"))
        verify_engine(lock, meta)
        if (info["versions"] != {**meta["versions"], "rapidfuzz": lock["rapidfuzz"]}
                or info["device"] != meta["ocr"]["device"]
                or info["input_sha256"] != meta["input_sha256"]
                or info["ids_sha256"] != meta["ids_sha256"]
                or info["predictions_sha256"] != meta["paired_outputs_sha256"]):
            raise ValueError(f"Metadata không khớp với summary.json ở {name}")
    return info


def check_summary(info, rows, texts):
    if summary(rows, texts) != (info["scores"], info["differences"]):
        raise ValueError("Thống kê tính lại không khớp phiên Kaggle")


if __name__ == "__main__":
    import csv

    run = verify()
    with (PROJECT / "04_results/per_page.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [{k: float(v) for k, v in row.items() if k != "page_id"} for row in csv.DictReader(stream)]
    ids = (PROJECT / "01_data/test_ids.txt").read_text(encoding="utf-8").splitlines()
    check_summary(run, rows, load_predictions(PROJECT / "03_predictions", ids, "test"))
    print(run["run_id"], "| Khớp manifest, cấu hình, log và thống kê của", len(ids), "trang test R.")
