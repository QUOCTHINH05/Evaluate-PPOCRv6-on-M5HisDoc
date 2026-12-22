"""V3.2 · Kiểm tra checkpoint V3.1 và tạo bộ dòng dùng chung cho hai nhánh."""
import argparse
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from check_freeze import CODE, text_hash
from evaluate_ar import normalize, read_label, write_csv
from predict import read_json, write_json, write_text
from prepare_data import add_data_args, id_text, read_splits
from v31_fetch import PADDLE_ROOT, _clone, _ensure, verify_repo
from v31_prepare import (ALPHABET_SHA256, DICT_PATH, MAX_CHARS, label_error,
                         prepare_split, read_dictionary, sha)
from v31_train import file_hash

ANCHOR = "86ffdd7e74598350bae454090bb51bc3ee53d6c2e3c6dab5f017da847a2cacfb"
EXTENDED = "5f75e83a9bfa9efcecf2ce6e159c1844142478569818043ab29ab38a0ef0d420"
WEIGHT = "epoch_02.pdparams"
SIZES = {"pilot": (30, 20, 128, 4, 1), "full": (2000, 800, 2048, 800, 200)}
BRANCHES = ("A", "B")
STAGES = (1, 2)


def source_hash():
    from v31_bundle import source_files
    files = [*source_files(), "v32_prepare.py", "v32_train.py"]
    return sha("".join(text_hash(CODE / name) for name in files).encode())


def stage_checkpoint(source, work):
    """Đọc duy nhất trọng số đã chốt, kể cả khi Kaggle gắn nguyên ZIP."""
    if source.is_dir():
        source = source / "training" / WEIGHT
    dest = work / WEIGHT
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as z:
            entries = [e for e in z.infolist() if e.filename.split("/")[-2:] == ["training", WEIGHT]]
            if len(entries) != 1 or entries[0].file_size != 232651336:
                raise ValueError("ZIP cần chứa đúng checkpoint epoch 2 của SN14_v31_full")
            with TemporaryDirectory(dir=work) as tmp:
                path = Path(tmp) / WEIGHT
                with z.open(entries[0]) as inp, path.open("wb") as out:
                    shutil.copyfileobj(inp, out)
                if file_hash(path) != ANCHOR:
                    raise ValueError("Sai SHA-256 checkpoint trong ZIP")
                path.replace(dest)
    else:
        if file_hash(source) != ANCHOR:
            raise ValueError("Cần epoch_02.pdparams của lần V3.1 đạt 74,355080%")
        if source.resolve() != dest.resolve():
            shutil.copyfile(source, dest)
    if file_hash(dest) != ANCHOR:
        raise ValueError("Sai SHA-256 sau khi sao chép trọng số")


def extensions(lines, original, minimum=10):
    """Lọc lặp vì loại một chữ có thể làm mất mẫu của chữ khác trong cùng dòng."""
    counts = Counter("".join(lines))
    extra = {c for c, n in counts.items() if n >= minimum and c not in original}
    while True:
        allowed = original | extra
        lines = [s for s in lines if label_error(s, allowed, MAX_CHARS) is None]
        usable = Counter("".join(lines))
        keep = {c for c in extra if usable[c] >= minimum}
        if extra == keep:
            return [{"character": c, "unicode_codepoint": f"U+{ord(c):04X}",
                     "train_total": counts[c], "train_usable": usable[c]}
                    for c in sorted(keep, key=lambda c: (-usable[c], ord(c)))]
        extra = keep


def dictionaries(data):
    chars = (data / "dictionary.txt").read_text(encoding="utf-8").splitlines()
    old = chars[:18708]
    if (len(chars) != 19170 or len(set(chars)) != len(chars)
            or sha(id_text(old).encode()) != ALPHABET_SHA256
            or sha(id_text(chars).encode()) != EXTENDED):
        raise ValueError("Sai nội dung hoặc thứ tự từ điển V3.2")
    return old, chars


def prepare(data_root, work_dir, source, mode, paddle_root=PADDLE_ROOT):
    _ensure(paddle_root, _clone, verify_repo)
    work_dir.mkdir(parents=True, exist_ok=True)
    stage_checkpoint(source, work_dir)
    train_pages, dev_pages, cap, _, _ = SIZES[mode]
    ids = read_splits(data_root)
    folder = data_root / "M5HisDoc_regular"
    original, _ = read_dictionary(paddle_root)
    old = (paddle_root / DICT_PATH).read_text(encoding="utf-8").splitlines()
    lines = [normalize(t) for p in ids["train"]
             for t in read_label(folder / "label_textline" / f"{p}.txt").splitlines()]
    candidates = extensions(lines, original)
    extended = old + [row["character"] for row in candidates]
    if sha(id_text(extended).encode()) != EXTENDED:
        raise ValueError("Danh sách 462 chữ khác bản phân tích. Kiểm tra nhãn train M5HisDoc-R.")
    print(f"Từ điển {len(old)} + {len(candidates)} = {len(extended)} chữ", flush=True)
    target = work_dir / "data"
    reuse = target.exists()
    manifest = dict(version="V3.2", mode=mode, anchor_sha256=ANCHOR, source_sha256=source_hash(),
                    original_sha256=ALPHABET_SHA256, alphabet_sha256=EXTENDED,
                    train_pages=train_pages, dev_pages=dev_pages, max_length=MAX_CHARS,
                    opencv=cv2.__version__, numpy=np.__version__)
    with TemporaryDirectory(dir=work_dir) as tmp:
        data = target if reuse else Path(tmp) / "data"
        if reuse:
            saved = read_json(data / "manifest.json")
            if any(saved[k] != v for k, v in manifest.items()):
                raise ValueError("Thư mục đã dùng cho phiên khác, hãy chọn thư mục mới")
            dictionaries(data)
        else:
            write_text(data / "dictionary.txt", id_text(extended))
            write_csv(data / "candidates.csv", candidates)
        manifest["candidates_sha256"] = file_hash(data / "candidates.csv")
        # Chỉ cắt train một lần. A lấy tập con hợp lệ với từ điển gốc, B dùng tất cả.
        for name, pages, alphabet, limit in [
            ("train", ids["train"][:train_pages], set(extended), None),
            ("val", ids["val"][:dev_pages], original, cap),
            ("expanded", ids["val"][:dev_pages], set(extended), 2*cap),
        ]:
            manifest[name] = prepare_split(folder, data, name, pages, alphabet, MAX_CHARS, limit, reuse)
        rows = (data / "train.txt").read_text(encoding="utf-8").splitlines()
        manifest["control_lines"] = sum(set(t.split("\t")[1]) <= original for t in rows)
        if mode == "full" and (manifest["control_lines"], len(rows), manifest["val"]["kept"]) != (68150, 85944, 2048):
            raise ValueError("Số dòng khác bản phân tích V3.1")
        if reuse and manifest != saved:
            raise ValueError("Dữ liệu không khớp manifest cũ")
        if not reuse:
            write_json(data / "manifest.json", manifest)
            data.rename(target)
    print("Dòng train A / B", manifest["control_lines"], len(rows))
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_data_args(cli, select_split=False)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--work-dir", required=True, type=Path)
    cli.add_argument("--mode", required=True, choices=SIZES)
    cli.add_argument("--paddle-root", type=Path, default=PADDLE_ROOT)
    prepare(**vars(cli.parse_args()))
