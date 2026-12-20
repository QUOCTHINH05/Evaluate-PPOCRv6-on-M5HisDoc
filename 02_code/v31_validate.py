"""Chấm toàn trang trên validation R. Một lượt phát hiện, hai bộ nhận dạng, ba bản chép."""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from statistics import fmean

from check_freeze import LOCK, text_hash, verify_code
from evaluate_ar import (check_order_only, normalize, rapidfuzz_version, read_label,
                         score_page, write_csv)
from predict import (digest, extract_regions, get_settings, read_json, transcribe,
                     write_json, write_text)
from prepare_data import SIZES, add_data_args, id_text, image_paths, read_splits

METHODS = ("native", "v2", "v31")


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def recognizer_config(path, name):
    import yaml

    config = yaml.safe_load((path / "inference.yml").read_text(encoding="utf-8"))
    post = config["PostProcess"]
    if config["Global"]["model_name"] != name or post["name"] != "CTCLabelDecode":
        raise ValueError(f"{path} cần {name} với CTCLabelDecode")
    transforms = config["PreProcess"]["transform_ops"]
    resize = [t["RecResizeImg"]["image_shape"] for t in transforms if "RecResizeImg" in t]
    if resize != [[3, 48, 320]]:
        raise ValueError(f"{path} khác kích thước đầu vào V2")
    return post["character_dict"]


def settings_for(device, model_dir):
    lock = verify_code()
    settings = get_settings(device)
    if settings["checkpoints_sha256"] != lock["checkpoints_sha256"]:
        raise ValueError("Checkpoint phát hiện hoặc nhận dạng gốc đã khác bản khóa V2")
    versions = settings["versions"]
    for package in ("paddlex", "paddleocr"):
        if versions[package] != lock["versions"][package]:
            raise ValueError(f"Cần {package}=={lock['versions'][package]}")
    paddle = "paddlepaddle" if device == "cpu" and "paddlepaddle" in versions else "paddlepaddle-gpu"
    if versions.get(paddle) != lock["versions"]["paddlepaddle-gpu"]:
        raise ValueError(f"Cần {paddle}=={lock['versions']['paddlepaddle-gpu']}")

    name = settings["ocr"]["text_recognition_model_name"]
    original = Path(os.environ["PADDLE_PDX_CACHE_HOME"]) / "official_models" / name
    base_hashes = settings["checkpoints_sha256"][name]
    exported = {file: digest(model_dir / file) for file in base_hashes}
    if exported["inference.pdiparams"] == base_hashes["inference.pdiparams"]:
        raise ValueError("V3.1 đang dùng trọng số gốc. Hãy xuất checkpoint đã fine-tune.")
    alphabet = recognizer_config(original, name)
    if recognizer_config(model_dir, name) != alphabet:
        raise ValueError("Từ điển hoặc thứ tự ký tự V3.1 đã thay đổi")
    return {
        **settings, "v31_export_sha256": exported, "order": lock["order"],
        "v2_lock_sha256": text_hash(LOCK), "validator_sha256": text_hash(Path(__file__)),
        "dictionary_size": len(alphabet), "dictionary_sha256": sha(id_text(alphabet)),
        "rapidfuzz": rapidfuzz_version,
    }


def read_crops(predict, crops, batch_size):
    # Giống PaddleX OCR 3.7.2. Nhóm theo tỷ lệ ảnh trước khi đệm, trả lại thứ tự vùng gốc.
    indices = sorted(range(len(crops)), key=lambda i: crops[i].shape[1] / crops[i].shape[0])
    results = predict(input=[crops[i] for i in indices], batch_size=batch_size)
    texts = [None] * len(crops)
    for index, item in zip(indices, results, strict=True):
        if not math.isfinite(item["rec_score"]) or item["rec_score"] < 0:
            raise ValueError("Điểm nhận dạng không hợp lệ")
        texts[index] = item["rec_text"]
    return texts


class PairedOCR:
    """Cả hai bộ nhận dạng cùng dùng vùng do PP-OCRv6 Medium gốc phát hiện."""

    def __init__(self, settings, model_dir):
        from paddleocr import PaddleOCR, TextRecognition
        from paddlex.inference.pipelines.components import CropByPolys

        config = settings["ocr"]
        self.order = settings["order"]
        self.batch_size = config["text_recognition_batch_size"]
        self.crop = CropByPolys(det_box_type="quad")
        self.original = PaddleOCR(**config)
        pipeline = self.original.paddlex_pipeline
        for predictor, key in [(pipeline.text_det_model, "text_detection_model_name"),
                               (pipeline.text_rec_model, "text_recognition_model_name")]:
            expected = settings["checkpoints_sha256"][config[key]]
            if any(digest(Path(predictor.model_dir) / f) != h for f, h in expected.items()):
                raise RuntimeError(f"PaddleX đã nạp sai trọng số {config[key]}")
        options = {k: config[k] for k in ("device", "enable_mkldnn", "cpu_threads") if k in config}
        self.tuned = TextRecognition(
            model_name=config["text_recognition_model_name"], model_dir=str(model_dir), **options)
        if Path(self.tuned.paddlex_predictor.model_dir).resolve() != model_dir.resolve():
            raise RuntimeError("PaddleX chưa nạp thư mục export V3.1")
        self.checked = False

    def __call__(self, path):
        result, = self.original.predict(input=str(path))
        regions = extract_regions(result.json)
        polys = result["rec_polys"]
        if len(polys) != len(result["dt_polys"]) or len(polys) != len(regions["rec_texts"]):
            raise ValueError(f"{path.name} có vùng bị loại dù ngưỡng nhận dạng bằng 0")
        texts = []
        if len(polys):
            crops = list(self.crop(result["doc_preprocessor_res"]["output_img"], polys))
            if len(crops) != len(polys):
                raise ValueError("Thiếu ảnh cắt từ polygon dự đoán")
            if not self.checked:
                # Bảo đảm cùng ảnh cắt và cách chia batch trước khi thay bộ nhận dạng.
                original = self.original.paddlex_pipeline.text_rec_model.predict
                if read_crops(original, crops, self.batch_size) != regions["rec_texts"]:
                    raise ValueError("Đọc lại các vùng bằng trọng số gốc không khớp V2")
                self.checked = True
            texts = read_crops(self.tuned.predict, crops, self.batch_size)
        tuned = extract_regions({"rec_texts": texts, "rec_polys": regions["rec_polys"]})
        return {
            "native": transcribe(regions, "baseline", self.order),
            "v2": transcribe(regions, "proposed", self.order),
            "v31": transcribe(tuned, "proposed", self.order),
        }


def predict_pages(paths, settings, model_dir, cache):
    key = sha(json.dumps(settings, sort_keys=True))
    predictions = {m: {} for m in METHODS}
    checksums = []
    engine = None
    for i, (page, path) in enumerate(paths.items(), 1):
        checksum = digest(path)
        checksums.append(checksum)
        # Tránh giới hạn đường dẫn trên Windows. Vẫn kiểm tra đủ hai SHA-256 trong tệp.
        file = cache / key[:20] / f"{page}_{checksum[:20]}.json"
        start = time.perf_counter()
        if file.exists():
            record = read_json(file)
            if (record["page_id"], record["image_sha256"], record["settings_sha256"]) != (page, checksum, key):
                raise ValueError(f"Sai nguồn cache {file}")
            texts = record["texts"]
        else:
            if engine is None:
                engine = PairedOCR(settings, model_dir)
            texts = engine(path)
            write_json(file, {"page_id": page, "image_sha256": checksum,
                              "settings_sha256": key, "texts": texts})
        for method in METHODS:
            if not isinstance(texts[method], str):
                raise ValueError(f"Thiếu bản chép {page}/{method}")
            predictions[method][page] = texts[method]
        print(f"[{i}/{len(paths)}] {page} • {time.perf_counter()-start:.2f} s", flush=True)
    check_order_only({"baseline": predictions["native"], "proposed": predictions["v2"]})
    return predictions, sha("".join(checksums))


def compare(rows, split):
    table = []
    for method in METHODS:
        values = [row[f"{method}_ar"] for row in rows]
        deltas = [value - row["v2_ar"] for value, row in zip(values, rows)]
        table.append({
            "split": split, "method": method, "n_pages": len(rows),
            "ar_percent": f"{fmean(values):.6f}", "delta_vs_v2_pp": f"{fmean(deltas):+.6f}",
            "better": sum(x > 0 for x in deltas), "equal": deltas.count(0),
            "worse": sum(x < 0 for x in deltas),
        })
    return table


def score_pages(ids, labels, predictions, out):
    rows = []
    for page in ids:
        gt = normalize(read_label(labels / f"{page}.txt"))
        row = {"page_id": page, "n": len(gt)}
        for method in METHODS:
            score = score_page(gt, predictions[method][page])
            for field in ("s", "d", "i", "ar"):
                row[f"{method}_{field}"] = score[field]
        row["delta_vs_v2_pp"] = row["v31_ar"] - row["v2_ar"]
        rows.append(row)
    table = compare(rows, "val")
    if len(ids) == SIZES["val"]:
        table.extend(compare(rows[:800], "dev_800"))
        table.extend(compare(rows[800:], "check_200"))
    write_csv(out / "per_page.csv", rows)
    write_csv(out / "comparison.csv", table)
    for row in table:
        print(f"{row['split']} • {row['method']} • AR {row['ar_percent']}% • "
              f"Δ V2 {row['delta_vs_v2_pp']} điểm phần trăm")


def validate(data_root, work_dir, device, model_dir, limit=None):
    if limit is not None and not 1 <= limit <= SIZES["val"]:
        raise ValueError("--limit phải nằm trong 1..1000")
    ids = read_splits(data_root)["val"][:limit]
    paths = image_paths(data_root, ids)
    folder = work_dir / "validation"
    out = folder / f"val_{limit or 'all'}"
    settings = settings_for(device, model_dir)
    predictions, input_hash = predict_pages(paths, settings, model_dir, folder / "cache")
    for method, texts in predictions.items():
        write_text(out / f"{method}.jsonl", "".join(
            json.dumps({"page_id": p, "text": texts[p]}, ensure_ascii=False) + "\n" for p in ids))
    score_pages(ids, data_root / "M5HisDoc_regular/label_textline", predictions, out)
    outputs = ["per_page.csv", "comparison.csv", *(f"{m}.jsonl" for m in METHODS)]
    write_json(out / "metadata.json", {
        **settings, "split": "val", "n_pages": len(ids), "input_sha256": input_hash,
        "ids_sha256": sha(id_text(ids)), "files_sha256": {f: digest(out / f) for f in outputs},
        "methods": {"native": "original + native", "v2": "original + aligned_graph",
                    "v31": "fine-tuned recognition + aligned_graph"},
    })
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    add_data_args(cli, select_split=False)
    cli.add_argument("--work-dir", type=Path, required=True)
    cli.add_argument("--model-dir", type=Path, help="Mặc định dùng WORK/export")
    cli.add_argument("--device", choices=["cpu", "gpu:0", "gpu:1"], default="gpu:0")
    cli.add_argument("--limit", type=int, help="Số trang validation đầu tiên. Mặc định chấm đủ 1.000.")
    args = cli.parse_args()
    model_dir = (args.model_dir or args.work_dir / "export").resolve()
    print(validate(args.data_root, args.work_dir, args.device, model_dir, args.limit))


if __name__ == "__main__":
    main()
