"""Giao thức B. Chạy ba hệ thống trên cùng ảnh trang và cùng vùng do detector dự đoán."""
import argparse
import json
from pathlib import Path

from check_freeze import LOCK, text_hash, verify_code
from predict import CONFIGS, digest, get_settings, read_json, write_json, write_text
from prepare_data import PROJECT, PREDICTIONS, add_data_args, id_text, image_paths, selection
from v31_validate import predict_pages, sha

R2 = CONFIGS / "r2.json"
FILES = {**PREDICTIONS, "r2": "v33_r2.jsonl"}


def check_export(model):
    lock = read_json(R2)
    if lock["v2_lock_sha256"] != text_hash(LOCK) or lock["remove_proposed"] != ["#"]:
        raise ValueError("Cấu hình V2 hoặc cách lọc khác thí nghiệm R2")
    for name, checksum in lock["export"]["files"].items():
        if digest(model / name) != checksum:
            raise ValueError(f"Checkpoint khác bản đã chốt R2 ở {name}")
    return lock


def settings_for(device, model):
    v2 = verify_code()
    lock = check_export(model)
    settings = get_settings(device)
    if settings["checkpoints_sha256"] != v2["checkpoints_sha256"]:
        raise ValueError("Trọng số PP-OCRv6 gốc khác cấu hình đã chốt")
    versions = settings["versions"]
    for name in ("paddleocr", "paddlex", "opencv-contrib-python", "paddlepaddle-gpu"):
        actual = "paddlepaddle" if name == "paddlepaddle-gpu" and "paddlepaddle" in versions else name
        if versions.get(actual) != v2["versions"][name]:
            raise ValueError(f"Sai phiên bản {actual}")
    return dict(**settings, order=v2["order"], r2_export=lock["export"],
                r2_lock_sha256=text_hash(R2), engine_sha256=text_hash(CONFIGS.parent / "v31_validate.py"))


def run(root, split, limit, model, device, output):
    ids, _ = selection(root, split, limit)
    paths = image_paths(root, ids)
    settings = settings_for(device, model)
    # PairedOCR dùng khóa 'v31' cho bộ nhận dạng thứ hai, ở đây nạp bản xuất R2 đã kiểm tra.
    texts, input_hash = predict_pages(paths, settings, model, output / "cache")
    streams = {"baseline": texts["native"], "proposed": texts["v2"],
               "r2": {p: t.replace("#", "") for p, t in texts["v31"].items()}}
    checksums = {}
    for method, name in FILES.items():
        path = output / "03_predictions" / name
        write_text(path, "".join(json.dumps({"page_id": p, "text": streams[method][p]},
                                            ensure_ascii=False) + "\n" for p in ids))
        checksums[method] = digest(path)
    for method, name in FILES.items():
        path = output / "03_predictions" / name
        tuned = method == "r2"
        write_json(path.with_suffix(".meta.json"), {
            **settings, "method": method, "split": split, "n_pages": len(ids),
            "ids_sha256": sha(id_text(ids)), "input_sha256": input_hash,
            "order": "native" if method == "baseline" else settings["order"],
            "fine_tuning": tuned, "remove_proposed": ["#"] if tuned else [],
            "predictions_sha256": checksums[method], "paired_outputs_sha256": checksums,
        })
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--model-dir", type=Path, default=CONFIGS.parent / "models/r2")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = args.output or PROJECT / "runs" / f"final_{args.split}_{args.limit or 'all'}"
    run(args.data_root, args.split, args.limit, args.model_dir.resolve(), args.device, folder)
