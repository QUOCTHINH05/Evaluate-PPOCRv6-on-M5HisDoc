"""
Run recognition on Protocol A line crops.

Both methods recognise a single-line crop with no preprocessing; tall crops
(height > 1.2 * width) are rotated 90 degrees CCW before recognition. The
baseline uses the stock PP-OCRv6 recognizer; the proposed method points
rec_model_dir at the included fine-tuned export.

  python 02_code/predict.py --config 02_code/configs/default.yaml \\
      --method baseline --manifest 01_data/manifest_test.jsonl \\
      --out 03_predictions/ppocrv6_baseline.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def orient_for_rec(img: Image.Image) -> Image.Image:
    """Rotate tall M5HisDoc line crops so the recognizer sees a horizontal strip."""
    w, h = img.size
    if h > w * 1.2:
        return img.rotate(90, expand=True)
    return img


def build_ocr(method_cfg: dict):
    """Prefer TextRecognition (Protocol A crops). Fall back to full PaddleOCR."""
    use_gpu = bool(method_cfg.get("use_gpu", False))
    device = "gpu" if use_gpu else "cpu"
    name = method_cfg.get("text_recognition_model_name")
    rec_dir = method_cfg.get("rec_model_dir")

    try:
        from paddleocr import TextRecognition

        kwargs: dict[str, Any] = {"device": device}
        if name:
            kwargs["model_name"] = name
        if rec_dir:
            kwargs["model_dir"] = rec_dir
        try:
            return TextRecognition(**kwargs)
        except TypeError:
            # Older signature without device / model_dir names.
            return TextRecognition()
    except Exception as e:
        print(f"TextRecognition unavailable ({e}); falling back to PaddleOCR.", file=sys.stderr)

    try:
        from paddleocr import PaddleOCR
    except ImportError as e:
        raise SystemExit(
            "paddleocr is not installed. Run: pip install -r 02_code/requirements.txt"
        ) from e

    kwargs = {
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
    }
    if name:
        kwargs["text_recognition_model_name"] = name
    if rec_dir:
        kwargs["text_recognition_model_dir"] = rec_dir
    try:
        return PaddleOCR(device=device, **kwargs)
    except TypeError:
        try:
            return PaddleOCR(use_gpu=use_gpu, **kwargs)
        except TypeError:
            return PaddleOCR(**kwargs)


def _extract_texts(result: Any) -> str:
    if result is None:
        return ""
    texts: list[str] = []

    def from_mapping(item: Any) -> None:
        if isinstance(item, dict):
            if "rec_text" in item and item["rec_text"] is not None:
                texts.append(str(item["rec_text"]))
            if "rec_texts" in item:
                texts.extend(str(t) for t in (item.get("rec_texts") or []) if t)
            if "text" in item and item["text"] is not None:
                texts.append(str(item["text"]))
            if "res" in item and isinstance(item["res"], dict):
                from_mapping(item["res"])
            return
        if hasattr(item, "rec_text") and getattr(item, "rec_text") is not None:
            texts.append(str(getattr(item, "rec_text")))
            return
        data = None
        for attr in ("json", "res", "data"):
            data = getattr(item, attr, None)
            if data is not None:
                break
        if isinstance(data, dict):
            from_mapping(data)

    if isinstance(result, list):
        if result and isinstance(result[0], list):
            for page in result:
                if not page:
                    continue
                for line in page:
                    try:
                        texts.append(line[1][0])
                    except (TypeError, IndexError, KeyError):
                        from_mapping(line)
        else:
            for item in result:
                from_mapping(item)
    else:
        from_mapping(result)

    return "".join(t for t in texts if t)


def recognize_one(ocr, image_path: Path) -> str:
    import numpy as np

    img = orient_for_rec(Image.open(image_path).convert("RGB"))
    return _extract_texts(ocr.predict(np.asarray(img)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", choices=["baseline", "proposed"], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for smoke tests")
    args = parser.parse_args()

    cfg = load_config(args.config)
    method_cfg = cfg[args.method]
    pre_mode = str(method_cfg.get("preprocess", "none")).strip().lower()
    rotate_mode = str(method_cfg.get("rotate", "auto")).strip().lower()
    if pre_mode not in ("none", ""):
        raise SystemExit(f"Unsupported preprocess mode {pre_mode!r}; this submission uses 'none'.")
    if rotate_mode != "auto":
        raise SystemExit(f"Unsupported rotate mode {rotate_mode!r}; this submission uses 'auto'.")

    ocr = build_ocr(method_cfg)

    rows = list(load_jsonl(args.manifest))
    if args.limit > 0:
        rows = rows[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out_f:
        for row in tqdm(rows, desc=f"predict:{args.method}"):
            img_rel = row["image_path"]
            img_path = args.project_root / img_rel
            if not img_path.exists():
                pred = ""
                print(f"WARNING: missing crop {img_path}", file=sys.stderr)
            else:
                try:
                    pred = recognize_one(ocr, img_path)
                except Exception as e:
                    print(f"WARNING: failed {img_path}: {e}", file=sys.stderr)
                    pred = ""
            out = {
                "split": row["split"],
                "page_id": row["page_id"],
                "line_id": row["line_id"],
                "pred": pred if pred is not None else "",
            }
            out_f.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
