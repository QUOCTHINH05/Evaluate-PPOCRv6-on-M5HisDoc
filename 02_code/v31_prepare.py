"""Cắt dòng M5HisDoc-R cho V3.1. Chỉ đọc ảnh và nhãn train, validation phát triển."""
import argparse
import hashlib
import json
from collections import Counter
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from evaluate_ar import normalize
from prepare_data import SIZES, add_data_args, id_text, read_splits

# Thứ tự 18.708 ký tự của PP-OCRv6_medium_rec gốc, mỗi ký tự kết thúc bằng LF.
ALPHABET_SHA256 = "b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d"
DICT_PATH = "ppocr/utils/dict/ppocrv6_dict.txt"
DEV_PAGES = 800
# NRTRLabelEncode dành hai vị trí cho <s> và </s> trong 25 token của mô hình.
MAX_CHARS = 23


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_dictionary(paddle_root):
    raw = (paddle_root / DICT_PATH).read_bytes()
    chars = raw.decode("utf-8").splitlines()
    if sha(id_text(chars).encode("utf-8")) != ALPHABET_SHA256:
        raise ValueError("Sai từ điển hoặc thứ tự ký tự PP-OCRv6_medium_rec gốc")
    return set(chars), sha(raw)


def label_error(text, alphabet, max_length):
    if not text:
        return "empty"
    if len(text) > max_length:
        return "too_long"
    if not set(text) <= alphabet:
        return "oov"
    # PPLCNetV4 tạo 40 bước CTC lúc train. Hai ký tự giống nhau cần một blank xen giữa.
    if len(text) + sum(a == b for a, b in zip(text, text[1:])) > 40:
        return "ctc_overflow"
    return None


def quad(coords):
    """Khớp CropByPolys('quad') của PaddleX kể cả khi nhãn có hơn bốn đỉnh."""
    points = np.asarray(coords.split(","), dtype=np.float64).reshape(-1, 2)
    if len(points) < 4 or not np.isfinite(points).all():
        raise ValueError("Đa giác không hợp lệ")
    rect = cv2.minAreaRect(points.astype(np.int32))
    corners = sorted(cv2.boxPoints(rect), key=lambda p: p[0])
    tl, bl = sorted(corners[:2], key=lambda p: p[1])
    tr, br = sorted(corners[2:], key=lambda p: p[1])
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    if w < 1 or h < 1:
        return None
    return np.float32([tl, tr, br, bl]), w, h


def crop(image, box):
    src, w, h = box
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    patch = cv2.warpPerspective(image, matrix, (w, h), flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REPLICATE)
    return np.rot90(patch) if h / w >= 1.5 else patch


def eligible(folder, ids, alphabet, max_length):
    counts = Counter(total=0, empty=0, too_long=0, oov=0, ctc_overflow=0, degenerate=0)
    labels = hashlib.sha256()
    rows = []
    for page in ids:
        path = folder / "label_textline" / f"{page}.txt"
        raw = path.read_bytes()
        labels.update(hashlib.sha256(raw).digest())
        for number, row in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
            if not row.strip():
                continue
            counts["total"] += 1
            coords, _, text = row.rpartition(",")
            text = normalize(text)
            try:
                box = quad(coords)
            except (ValueError, cv2.error) as e:
                raise ValueError(f"{path}, dòng {number}: sai tọa độ") from e
            # Các lý do loại trừ lẫn nhau. Bỏ cả dòng có chữ ngoài từ điển.
            reason = label_error(text, alphabet, max_length)
            if reason or box is None:
                counts[reason or "degenerate"] += 1
            else:
                rows.append((page, number, box, text))
    return rows, dict(counts, pages=len(ids), labels_sha256=labels.hexdigest(),
                      ids_sha256=sha(id_text(ids).encode("utf-8")))


def prepare_split(folder, output, split, ids, alphabet, max_length, cap, reuse):
    print(f"{split}: kiểm tra nhãn của {len(ids)} trang R", flush=True)
    rows, stats = eligible(folder, ids, alphabet, max_length)
    if not rows:
        raise ValueError(f"{split}: không còn dòng hợp lệ, hãy tăng số trang")
    # Lấy trung điểm của các khoảng đều trên toàn bộ danh sách dòng hợp lệ.
    eligible_count = len(rows)
    if cap and len(rows) > cap:
        rows = [rows[(2*i+1)*len(rows)//(2*cap)] for i in range(cap)]
    stats["kept"] = len(rows)
    stats["subsampled"] = eligible_count - len(rows)
    pages = {page: list(lines) for page, lines in groupby(rows, key=lambda r: r[0])}
    stats["pages_used"] = len(pages)
    records = []
    images, crops = hashlib.sha256(), hashlib.sha256()
    for i, page in enumerate(ids, 1):
        if i % 100 == 0 or i == len(ids):
            print(f"{split}: {i}/{len(ids)} trang", flush=True)
        if page not in pages:
            continue
        path = folder / "images" / f"{page}.jpg"
        raw = path.read_bytes()
        images.update(hashlib.sha256(raw).digest())
        if not reuse:
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Không đọc được ảnh {path}")
            (output / split / page).mkdir(parents=True)
        for _, number, box, text in pages[page]:
            relative = f"{split}/{page}/{number:04}.jpg"
            target = output / relative
            if reuse:
                encoded = target.read_bytes()
            else:
                ok, encoded = cv2.imencode(".jpg", crop(image, box), [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise ValueError(f"Không mã hóa được ảnh dòng {relative}")
                target.write_bytes(encoded)
            crops.update(hashlib.sha256(encoded).digest())
            records.append(f"{relative}\t{text}\n")
    index = output / f"{split}.txt"
    data = "".join(records).encode("utf-8")
    if reuse:
        if index.read_bytes() != data:
            raise ValueError(f"{index} khác dữ liệu đã kiểm tra. Chọn --work-dir mới.")
    else:
        index.write_bytes(data)
    stats.update(list_sha256=sha(data), images_sha256=images.hexdigest(),
                 crops_sha256=crops.hexdigest())
    print(split, {k: v for k, v in stats.items() if not k.endswith("_sha256")}, flush=True)
    return stats


def prepare(data_root, paddle_root, work_dir, train_pages=SIZES["train"], val_pages=DEV_PAGES,
            max_length=MAX_CHARS, val_lines=None):
    if not 1 <= train_pages <= SIZES["train"] or not 1 <= val_pages <= DEV_PAGES:
        raise ValueError("Chỉ dùng 1–2.000 trang train và 1–800 trang val đầu tiên")
    if not 1 <= max_length <= MAX_CHARS or (val_lines is not None and val_lines < 1):
        raise ValueError("--max-length phải trong 1–23, --val-lines phải dương")
    splits = read_splits(data_root)
    alphabet, raw_sha = read_dictionary(paddle_root)
    manifest = dict(version="V3.1", dataset="M5HisDoc-R", dict_sha256=raw_sha,
                    alphabet_sha256=ALPHABET_SHA256, dict_size=len(alphabet),
                    max_length=max_length, val_lines=val_lines, train_pages=train_pages,
                    val_pages=val_pages, opencv=cv2.__version__, numpy=np.__version__,
                    prepare_sha256=sha(Path(__file__).read_text(encoding="utf-8").encode()))
    work_dir.mkdir(parents=True, exist_ok=True)
    target = work_dir / "data"
    reuse = target.exists()
    if reuse:
        previous = target / "manifest.json"
        if not previous.is_file():
            raise ValueError(f"{target} thiếu manifest.json. Chọn --work-dir mới.")
        saved = json.loads(previous.read_text(encoding="utf-8"))
        if any(saved.get(k) != v for k, v in manifest.items()):
            raise ValueError("Cấu hình tạo dữ liệu đã thay đổi. Chọn --work-dir mới.")
    # Chỉ đưa thư mục hoàn chỉnh vào đường dẫn mà chương trình huấn luyện đọc.
    with TemporaryDirectory(dir=work_dir, prefix=".prepare-") as tmp:
        output = target if reuse else Path(tmp) / "data"
        for split, limit, cap in [("train", train_pages, None), ("val", val_pages, val_lines)]:
            manifest[split] = prepare_split(data_root / "M5HisDoc_regular", output, split,
                                            splits[split][:limit], alphabet, max_length, cap, reuse)
            if reuse and saved[split] != manifest[split]:
                raise ValueError(f"Dữ liệu {split} đã thay đổi. Chọn --work-dir mới.")
        if not reuse:
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                                   encoding="utf-8", newline="\n")
            output.rename(target)
    print("Đã xác minh" if reuse else "Đã tạo", target)
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_data_args(cli, select_split=False)
    cli.add_argument("--paddle-root", required=True, type=Path, help="Thư mục mã nguồn PaddleOCR v3.7.0")
    cli.add_argument("--work-dir", required=True, type=Path)
    cli.add_argument("--train-pages", type=int, default=SIZES["train"])
    cli.add_argument("--val-pages", type=int, default=DEV_PAGES)
    cli.add_argument("--val-lines", type=int, help="Lấy đều tối đa N dòng hợp lệ để chọn checkpoint")
    cli.add_argument("--max-length", type=int, default=MAX_CHARS, help="Tối đa 23 ký tự cho NRTR")
    prepare(**vars(cli.parse_args()))
