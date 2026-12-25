"""
Crop text-line images from M5HisDoc using official label coordinates (Protocol A).

Supports common label_textline layouts:
  - quad8: x1,y1,x2,y2,x3,y3,x4,y4,text
  - xyxy:  x1,y1,x2,y2,text
  - auto:  try quad8 then xyxy

Run from project root:
  python 02_code/scripts/crop_lines.py --config 02_code/configs/default.yaml --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import yaml
from PIL import Image
from tqdm import tqdm

# Allow importing sibling helpers when run as a script.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_split_ids(m5_root: Path, split_file: str) -> List[str]:
    path = m5_root / split_file
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # Accept "id" or "id.jpg"
        stem = Path(line).stem
        ids.append(stem)
    return ids


def parse_label_line(raw: str, fmt: str) -> Optional[Tuple[List[Tuple[float, float]], str]]:
    """
    Parse one label_textline row.

    R usually: x1,y1,...,x4,y4,text  (8 numbers)
    H often: denser polygon with many x,y pairs, then text.
    Strategy: consume leading floats; leftover fields are the transcription.
    """
    raw = raw.strip()
    if not raw:
        return None
    if "\t" in raw and "," not in raw.split("\t")[0]:
        parts = raw.split("\t")
    else:
        parts = raw.split(",")

    nums: List[float] = []
    text_start = 0
    for i, part in enumerate(parts):
        try:
            nums.append(float(part))
            text_start = i + 1
        except ValueError:
            break

    text = ",".join(parts[text_start:]).strip()
    # Some rows may use a tab between coords and text.
    if not text and text_start < len(parts):
        text = parts[text_start].strip()

    if len(nums) < 4 or not text:
        return None

    # Force classic 8-number quad when requested and available.
    if fmt == "quad8":
        if len(nums) < 8:
            return None
        nums = nums[:8]
    elif fmt == "xyxy":
        if len(nums) < 4:
            return None
        x1, y1, x2, y2 = nums[:4]
        return ([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], text)

    # Pair into points; drop a trailing orphan coordinate if odd count.
    if len(nums) % 2 == 1:
        nums = nums[:-1]
    pts = [(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)]
    if len(pts) < 2:
        return None
    return pts, text


def axis_aligned_box(pts: List[Tuple[float, float]]) -> Tuple[int, int, int, int]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1, y1 = int(min(xs)), int(min(ys))
    x2, y2 = int(max(xs) + 0.999), int(max(ys) + 0.999)
    return x1, y1, x2, y2


def order_corners(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    import numpy as np

    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)
    sums = arr.sum(axis=1)
    diffs = np.diff(arr, axis=1).ravel()
    rect[0] = arr[np.argmin(sums)]
    rect[2] = arr[np.argmax(sums)]
    rect[1] = arr[np.argmin(diffs)]
    rect[3] = arr[np.argmax(diffs)]
    return rect


def warp_quad_crop(img: Image.Image, pts: List[Tuple[float, float]]) -> Image.Image:
    """Perspective-warp the label polygon to a straight rectangle.

    Hard (H) pages are geometrically transformed, so their line polygons are
    slanted. An axis-aligned box then includes neighbouring columns. Warping
    the polygon itself to a rectangle rectifies the line using only the label
    coordinates already provided for cropping.
    """
    import cv2
    import numpy as np

    if len(pts) == 4:
        src = order_corners(pts)
    else:
        rect = cv2.minAreaRect(np.asarray(pts, dtype=np.float32))
        src = order_corners(cv2.boxPoints(rect).tolist())
    (tl, tr, br, bl) = src
    width = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    width = max(1, width)
    height = max(1, height)
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    arr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    warped = cv2.warpPerspective(
        arr, matrix, (width, height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
    )
    return Image.fromarray(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))


def crop_page(
    image_path: Path,
    label_path: Path,
    out_dir: Path,
    split_tag: str,
    page_id: str,
    label_format: str,
    crop_mode: str = "bbox",
    crops_rel_root: str = "01_data/crops",
) -> List[dict]:
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    rows = []
    lines = label_path.read_text(encoding="utf-8").splitlines()
    out_dir.mkdir(parents=True, exist_ok=True)

    line_idx = 0
    for raw in lines:
        parsed = parse_label_line(raw, label_format)
        if parsed is None:
            continue
        pts, text = parsed
        x1, y1, x2, y2 = axis_aligned_box(pts)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        if crop_mode == "quad":
            crop = warp_quad_crop(img, pts)
        else:
            crop = img.crop((x1, y1, x2, y2))
        line_id = str(line_idx)
        rel = f"{split_tag}/{page_id}/{line_id}.png"
        crop_path = out_dir / split_tag / page_id / f"{line_id}.png"
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(crop_path)
        rows.append(
            {
                "split": split_tag,
                "page_id": page_id,
                "line_id": line_id,
                "gt_text": text,
                "image_path": str(Path(crops_rel_root) / rel).replace("\\", "/"),
                "box": [x1, y1, x2, y2],
            }
        )
        line_idx += 1
    return rows


def process_class_split(
    m5_root: Path,
    class_name: str,
    split_tag: str,
    page_ids: List[str],
    crops_root: Path,
    label_format: str,
    crop_mode: str = "bbox",
    crops_rel_root: str = "01_data/crops",
) -> List[dict]:
    images = m5_root / class_name / "images"
    labels = m5_root / class_name / "label_textline"
    if not images.is_dir():
        raise FileNotFoundError(f"Missing images dir: {images}")
    if not labels.is_dir():
        raise FileNotFoundError(f"Missing label_textline dir: {labels}")

    all_rows = []
    missing = 0
    for page_id in tqdm(page_ids, desc=f"crop {split_tag}"):
        # Try common extensions
        img_path = None
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
            cand = images / f"{page_id}{ext}"
            if cand.exists():
                img_path = cand
                break
        label_path = labels / f"{page_id}.txt"
        if img_path is None or not label_path.exists():
            missing += 1
            continue
        all_rows.extend(
            crop_page(
                img_path, label_path, crops_root, split_tag, page_id, label_format,
                crop_mode=crop_mode, crops_rel_root=crops_rel_root,
            )
        )
    if missing:
        print(f"WARNING: {missing} pages skipped (missing image or label) in {split_tag}", file=sys.stderr)
    return all_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument(
        "--crop-mode", choices=["bbox", "quad"], default=None,
        help="bbox: axis-aligned box crop. quad: perspective-warp the label polygon "
             "to a straight rectangle (rectifies slanted Hard line polygons). "
             "Default: crop_mode from the config, else bbox.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    m5_cfg = Path(cfg["m5hisdoc_root"])
    m5 = m5_cfg if m5_cfg.is_absolute() else args.project_root / m5_cfg
    split_rel = cfg["split_files"][args.split]
    page_ids = read_split_ids(m5, split_rel)

    crop_mode = args.crop_mode or cfg.get("crop_mode", "bbox")
    if crop_mode == "quad":
        crops_rel_root = cfg.get("crops_quad_dir", "01_data/crops_quad")
        crops_root = args.project_root / crops_rel_root
        manifest_path = args.project_root / cfg["manifest_dir"] / f"manifest_{args.split}_quad.jsonl"
    else:
        crops_rel_root = cfg["crops_dir"]
        crops_root = args.project_root / cfg["crops_dir"]
        manifest_path = args.project_root / cfg["manifest_dir"] / f"manifest_{args.split}.jsonl"
    label_format = cfg.get("label_format", "auto")

    rows = []
    rows += process_class_split(
        m5, cfg["class_R"], "R", page_ids, crops_root, label_format,
        crop_mode=crop_mode, crops_rel_root=crops_rel_root,
    )
    rows += process_class_split(
        m5, cfg["class_H"], "H", page_ids, crops_root, label_format,
        crop_mode=crop_mode, crops_rel_root=crops_rel_root,
    )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} lines to {manifest_path}")


if __name__ == "__main__":
    main()
