"""PP-OCRv6 toàn trang. Không dùng nhãn. Mỗi ảnh chỉ cần chạy mạng một lần."""
import argparse
import hashlib
import json
import math
import os
import platform
import time
from importlib import metadata
from pathlib import Path

from prepare_data import PROJECT, PREDICTIONS, add_data_args, image_paths, selection
from reading_order import order_indices

CONFIGS = Path(__file__).resolve().parent / "configs"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    temp.replace(path)


def write_json(path, payload):
    write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def extract_regions(result):
    """Lấy vùng đã qua nhận dạng để polygon khớp 1-1 với văn bản."""
    data = result.get("res", result)
    texts, polygons = data["rec_texts"], data["rec_polys"]
    if len(texts) != len(polygons) or not all(isinstance(t, str) for t in texts):
        raise ValueError("rec_texts và rec_polys không khớp")
    for poly in polygons:
        if len(poly) < 3 or any(len(p) != 2 or not all(map(math.isfinite, p)) for p in poly):
            raise ValueError("Polygon dự đoán không hợp lệ")
        xs, ys = zip(*poly)
        if max(xs) == min(xs) or max(ys) == min(ys):
            raise ValueError("Vùng dự đoán suy biến")
    return {"rec_texts": texts, "rec_polys": polygons}


def transcribe(regions, method, params):
    texts = regions["rec_texts"]
    order = (range(len(texts)) if method == "baseline"
             else order_indices(regions["rec_polys"], **params))
    return "\n".join(texts[i] for i in order)


def get_settings(device):
    config = read_json(CONFIGS / "ppocrv6.json")
    config.update(device=device)
    if device == "cpu":
        config.update(enable_mkldnn=False, cpu_threads=4)
    versions = {"python": platform.python_version()}
    for package in ("paddleocr", "paddlex", "paddlepaddle", "paddlepaddle-gpu",
                    "numpy", "opencv-contrib-python", "Pillow"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    if not {"paddlepaddle", "paddlepaddle-gpu"}.intersection(versions):
        raise RuntimeError("Thiếu PaddlePaddle. Kiểm tra môi trường và 02_code/requirements.txt.")
    home = Path(os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(PROJECT / ".cache/paddlex")))
    os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "BOS")
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    checkpoints = {}
    for module in ("text_detection", "text_recognition"):
        name = config[module + "_model_name"]
        folder = home / "official_models" / name
        if not (folder / "inference.pdiparams").is_file():
            from paddlex.inference.utils.official_models import official_models
            folder = Path(official_models[name])
        checkpoints[name] = {file: digest(folder / file)
                             for file in ("inference.json", "inference.yml", "inference.pdiparams")}
    return {"ocr": config, "versions": versions, "checkpoints_sha256": checkpoints}


def run_ocr(paths, settings):
    # Cache riêng theo phiên bản, cấu hình, checkpoint và nội dung từng ảnh.
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    folder = PROJECT / "runs" / "ocr_cache" / key
    engine = None
    pages = {}
    for i, (page, path) in enumerate(paths.items(), 1):
        checksum = digest(path)
        cache = folder / f"{page}_{checksum}.json"
        if not cache.exists():
            if engine is None:
                from paddleocr import PaddleOCR
                engine = PaddleOCR(**settings["ocr"])
            start = time.perf_counter()
            results = list(engine.predict(input=str(path)))
            if len(results) != 1:
                raise RuntimeError(f"{page}: cần một kết quả OCR, nhận được {len(results)}")
            regions = extract_regions(results[0].json)
            regions["seconds"] = time.perf_counter() - start
            regions["image_sha256"] = checksum
            write_json(cache, regions)
            print(f"[{i}/{len(paths)}] {page}: {len(regions['rec_texts'])} vùng, "
                  f"{regions['seconds']:.2f} s", flush=True)
        else:
            regions = read_json(cache)
            extract_regions(regions)
            if regions["image_sha256"] != checksum:
                raise ValueError(f"Sai mã kiểm tra ảnh trong {cache}")
        pages[page] = regions
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--method", choices=["both", *PREDICTIONS], default="both")
    parser.add_argument("--device", default="cpu", help="cpu hoặc gpu:0")
    parser.add_argument("--order-config", type=Path, default=CONFIGS / "proposed.json")
    args = parser.parse_args()
    ids, output = selection(args.data_root, args.split, args.limit)
    paths = image_paths(args.data_root, ids)
    params = {}
    if args.method != "baseline":
        params = read_json(args.order_config)
        order_indices([], **params)  # kiểm tra tham số trước khi chạy mạng
    settings = get_settings(args.device)
    pages = run_ocr(paths, settings)
    manifest = {
        **settings, "split": args.split, "n_pages": len(ids),
        "input_sha256": hashlib.sha256("".join(r["image_sha256"] for r in pages.values()).encode()).hexdigest(),
        "ocr_seconds_excluding_init": sum(r["seconds"] for r in pages.values()),
        "fine_tuning": False,
    }
    for method, name in PREDICTIONS.items():
        if args.method not in (method, "both"):
            continue
        target = output / "03_predictions" / name
        rows = [{"page_id": page, "text": transcribe(regions, method, params)}
                for page, regions in pages.items()]
        write_text(target, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        write_json(target.with_suffix(".meta.json"), {
            **manifest, "method": method, "order": "native" if method == "baseline" else params,
            "predictions_sha256": digest(target),
        })
        print(f"{target}: {len(rows)} trang, {sum(not r['text'].strip() for r in rows)} rỗng")


if __name__ == "__main__":
    main()
