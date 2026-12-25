"""
Build a PaddleX-style recognition dataset from Protocol A manifests.

Layout:
  <out>/
    images/<split>_<page>_<line>.png   (rotated horizontal when tall)
    train.txt / val.txt                (images/...\\tlabel)
    dict.txt                           (PP-OCRv6 character list)

  python 02_code/scripts/prepare_rec_finetune_data.py \\
      --project-root . \\
      --train-manifest 01_data/manifest_train_quad.jsonl \\
      --val-manifest 01_data/manifest_val_expanded_quad.jsonl \\
      --out 01_data/rec_finetune_init
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def orient_horizontal(img: Image.Image) -> Image.Image:
    w, h = img.size
    if h > w * 1.2:
        return img.rotate(90, expand=True)
    return img


def write_split(rows, project_root: Path, images_dir: Path, list_path: Path, prefix: str) -> int:
    n = 0
    lines: list[str] = []
    for row in rows:
        text = (row.get("gt_text") or "").replace("\t", " ").replace("\n", "").replace("\r", "")
        if not text:
            continue
        src = project_root / row["image_path"]
        if not src.exists():
            print(f"WARNING: missing {src}")
            continue
        name = f"{prefix}_{row['split']}_{row['page_id']}_{row['line_id']}.png"
        dst = images_dir / name
        img = Image.open(src).convert("RGB")
        img = orient_horizontal(img)
        img.save(dst)
        rel = f"images/{name}"
        lines.append(f"{rel}\t{text}")
        n += 1
    list_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return n


def export_dict_from_inference_yml(yml_path: Path, out_dict: Path) -> int:
    """Parse character_dict list from PP-OCRv6 inference.yml."""
    chars: list[str] = []
    in_list = False
    with yml_path.open(encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if line.strip().startswith("character_dict:"):
                in_list = True
                continue
            if not in_list:
                continue
            # End of list: next top-level key (no leading spaces / dash)
            if line and not line.startswith(" ") and not line.startswith("-"):
                break
            s = line.strip()
            if not s.startswith("-"):
                continue
            item = s[1:].strip()
            if (item.startswith("'") and item.endswith("'")) or (
                item.startswith('"') and item.endswith('"')
            ):
                item = item[1:-1]
            # YAML single-quoted '' -> '
            item = item.replace("''", "'")
            chars.append(item)
    out_dict.write_text("\n".join(chars) + "\n", encoding="utf-8")
    return len(chars)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--inference-yml",
        type=Path,
        default=Path.home() / ".paddlex" / "official_models" / "PP-OCRv6_medium_rec" / "inference.yml",
    )
    args = parser.parse_args()

    out = args.out
    if out.exists():
        shutil.rmtree(out)
    images_dir = out / "images"
    images_dir.mkdir(parents=True)

    n_train = write_split(
        load_jsonl(args.train_manifest),
        args.project_root,
        images_dir,
        out / "train.txt",
        "train",
    )
    n_val = write_split(
        load_jsonl(args.val_manifest),
        args.project_root,
        images_dir,
        out / "val.txt",
        "val",
    )
    n_dict = export_dict_from_inference_yml(args.inference_yml, out / "dict.txt")
    print(f"Wrote {out}: train={n_train} val={n_val} dict_chars={n_dict}")


if __name__ == "__main__":
    main()
