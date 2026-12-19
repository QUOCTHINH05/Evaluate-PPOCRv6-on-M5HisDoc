"""Kiểm tra danh sách chính thức. Bước này không đọc nội dung nhãn."""
import argparse
import hashlib
import os
import re
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SIZES = {"train": 2000, "val": 1000, "test": 1000}
# SHA-256 của danh sách theo thứ tự gốc, UTF-8, kết thúc mỗi ID bằng LF.
DIGESTS = {
    "train": "80a21212d0cf1514b86c2a43f572e8aa516c46c5521805c533ca0b19ab99174b",
    "val": "f2544e62575f00525adfaccf328e95ff5ea6e78febeb1aa0d0509ab59b6e604b",
    "test": "9232b84bd4de3e011cc7257757230260fbea50c8cb460f3a39cfb1c9a2b2fe10",
}
PREDICTIONS = {"baseline": "ppocrv6_baseline.jsonl", "proposed": "proposed_method.jsonl"}


def add_data_args(parser, *, select_split=True):
    root = os.getenv("M5HISDOC_ROOT")
    parser.add_argument("--data-root", type=Path, required=not root, default=root,
                        help="Thư mục chứa split_*.txt và M5HisDoc_regular")
    if select_split:
        parser.add_argument("--split", choices=["val", "test"], default="val")
        parser.add_argument("--limit", type=int, help="Chỉ dùng với val")


def id_text(ids):
    return "".join(page + "\n" for page in ids)


def read_splits(root):
    seen = set()
    splits = {}
    for split, size in SIZES.items():
        path = root / f"split_{split}.txt"
        ids = [s.strip() for s in path.read_text(encoding="utf-8-sig").splitlines()]
        if len(ids) != size or len(set(ids)) != size or seen.intersection(ids):
            raise ValueError(f"{path}: cần {size} ID riêng, không giao với split khác")
        if not all(re.fullmatch(r"image_[0-9]+", page) for page in ids):
            raise ValueError(f"{path}: mã trang không hợp lệ")
        digest = hashlib.sha256(id_text(ids).encode()).hexdigest()
        if digest != DIGESTS[split]:
            raise ValueError(f"{path}: ID hoặc thứ tự khác bản M5HisDoc của lớp. Kiểm tra nguồn.")
        splits[split] = ids
        seen.update(ids)
    return splits


def selection(root, split, limit):
    if split == "test" and limit is not None:
        raise ValueError("Test bắt buộc đủ 1.000 trang R. Chạy thử bằng --split val.")
    if limit is not None and not 1 <= limit <= SIZES[split]:
        raise ValueError("--limit phải trong khoảng 1..1000")
    ids = read_splits(root)[split]
    stored = PROJECT / "01_data" / f"{split}_ids.txt"
    if stored.read_text(encoding="utf-8-sig").splitlines() != ids:
        raise ValueError(f"{stored} không khớp split gốc. Kiểm tra và chạy prepare_data.py.")
    output = PROJECT if split == "test" else PROJECT / "runs" / f"val_{limit or 'all'}"
    return ids[:limit], output


def image_paths(root, ids):
    folder = root / "M5HisDoc_regular" / "images"
    paths = {page: folder / f"{page}.jpg" for page in ids}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Thiếu {len(missing)} ảnh R, ví dụ {missing[:3]}")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser, select_split=False)
    root = parser.parse_args().data_root
    splits = read_splits(root)
    for split, ids in splits.items():
        image_paths(root, ids)
        print(f"{split}: {len(ids)} ảnh R")
    directory = PROJECT / "01_data"
    directory.mkdir(exist_ok=True)
    for split, ids in splits.items():
        (directory / f"{split}_ids.txt").write_text(id_text(ids), encoding="utf-8", newline="\n")
    print("Đã kiểm tra các split và ghi ID vào", directory)


if __name__ == "__main__":
    main()
