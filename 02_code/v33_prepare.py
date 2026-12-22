"""V3.3 · Tiếp tục B2 trên đúng bộ dòng V3.2. Tần suất chữ chỉ lấy từ train."""
import argparse
import csv
import shutil
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from check_freeze import CODE, text_hash, verify_code
from evaluate_ar import normalize, read_label, write_csv
from predict import read_json, write_json, write_text
from prepare_data import add_data_args, id_text, read_splits
from v31_fetch import PADDLE_ROOT, _clone, _ensure, verify_repo
from v31_prepare import DICT_PATH, MAX_CHARS, prepare_split, read_dictionary, sha
from v31_train import file_hash
from v32_bundle import source_files as previous_files
from v32_prepare import EXTENDED, SIZES, STAGES, dictionaries, extensions

B2 = "46128bf15664d579e8fcac30b2e5eafa5b20e44c360770a94fdf617b011218ff"
CANDIDATES_SHA = "e69b2aab384e9cc6795ecdee4c670928ce1a442773189b381c29901d2fb380e5"
INDEX_SHA = {
    "train": "ab0c0278861f2dcffc6f24196ee4cf7fe7effb73821114bdaa7ee7af46ee20a5",
    "val": "86b06d69a656475834129aec0f4eb5857fabdbcf4d2d71d3f489b976c4ba181b",
    "expanded": "81c77c5eb373447b6b55aef6da74a777c0c2010dc985472535c6a608b437e952",
}
BRANCHES = ("U", "R")
WEIGHT = "stage_2.pdparams"
THRESHOLD = 100


def source_files():
    return [*previous_files(), "v33_prepare.py", "v33_train.py", "v33_validate.py", "v33_bundle.py"]


def training_code_hash():
    return sha("".join(text_hash(CODE / p) for p in [*previous_files(), "v33_prepare.py",
                                                       "v33_train.py"]).encode())


def stage_b2(source, work):
    """Chỉ trích trọng số B2 đã biết, không thực thi mã trong ZIP."""
    target = work / WEIGHT
    if source.is_dir():
        source = source / "B" / WEIGHT if (source / "B").is_dir() else source / WEIGHT
    with TemporaryDirectory(dir=work) as tmp:
        staged = Path(tmp) / WEIGHT
        if source.suffix.lower() == ".zip":
            with zipfile.ZipFile(source) as z:
                entries = [i for i in z.infolist()
                           if i.filename.split("/")[-2:] == ["B", WEIGHT]]
                if len(entries) != 1 or entries[0].file_size != 234900352:
                    raise ValueError("ZIP cần chứa đúng B/stage_2.pdparams của V3.2 full")
                with z.open(entries[0]) as inp, staged.open("wb") as dest:
                    shutil.copyfileobj(inp, dest)
        else:
            shutil.copyfile(source, staged)
        if file_hash(staged) != B2:
            raise ValueError("Cần B/stage_2.pdparams của V3.2 đạt 78,414375% AR. Sai SHA-256.")
        staged.replace(target)


def frequencies(data):
    path = data / "candidates.csv"
    if file_hash(path) != CANDIDATES_SHA:
        raise ValueError("Tần suất ký tự khác bộ train của B2")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {row["character"]: int(row["train_usable"]) for row in csv.DictReader(stream)}


def check_data(data):
    manifest = read_json(data / "manifest.json")
    old, extended = dictionaries(data)
    counts = frequencies(data)
    if (manifest["version"] != "V3.3" or manifest["anchor_sha256"] != B2
            or manifest["source_sha256"] != training_code_hash()
            or manifest["alphabet_sha256"] != EXTENDED or manifest["mode"] not in SIZES
            or list(counts) != extended[len(old):]):
        raise ValueError("Dữ liệu, từ điển hoặc mã nguồn V3.3 không khớp")
    if manifest["mode"] == "full":
        for name, expected in INDEX_SHA.items():
            if manifest[name]["list_sha256"] != expected:
                raise ValueError(f"Chỉ mục {name} khác lần chạy B2")
    return manifest, old, extended, counts


def prepare(data_root, work_dir, source, mode, paddle_root=PADDLE_ROOT):
    verify_code()
    work_dir.mkdir(parents=True, exist_ok=True)
    stage_b2(source, work_dir)
    print("Đã xác minh B2", B2[:16], flush=True)
    _ensure(paddle_root, _clone, verify_repo)
    splits = read_splits(data_root)
    folder = data_root / "M5HisDoc_regular"
    train_pages, dev_pages, cap, _, _ = SIZES[mode]
    original, _ = read_dictionary(paddle_root)
    base = (paddle_root / DICT_PATH).read_text(encoding="utf-8").splitlines()
    lines = [normalize(line) for p in splits["train"]
             for line in read_label(folder / "label_textline" / f"{p}.txt").splitlines()]
    candidates = extensions(lines, original)
    full = base + [r["character"] for r in candidates]
    if sha(id_text(full).encode()) != EXTENDED:
        raise ValueError("Sai từ điển B2. Kiểm tra nhãn train trước khi chạy tiếp.")
    manifest = dict(version="V3.3", mode=mode, anchor_sha256=B2, alphabet_sha256=EXTENDED,
                    source_sha256=training_code_hash(), candidates_sha256=CANDIDATES_SHA,
                    train_pages=train_pages, dev_pages=dev_pages, max_length=MAX_CHARS,
                    rare_below=THRESHOLD, rare_classes=sum(r["train_usable"] < THRESHOLD for r in candidates))
    target = work_dir / "data"
    reuse = target.exists()
    with TemporaryDirectory(dir=work_dir) as tmp:
        data = target if reuse else Path(tmp) / "data"
        if reuse:
            saved, *_ = check_data(data)
            if any(saved[k] != v for k, v in manifest.items()):
                raise ValueError("Thư mục dữ liệu khác cấu hình. Hãy dùng thư mục mới.")
        else:
            write_text(data / "dictionary.txt", id_text(full))
            write_csv(data / "candidates.csv", candidates)
            frequencies(data)
        for name, pages, chars, limit in (
                ("train", splits["train"][:train_pages], set(full), None),
                ("val", splits["val"][:dev_pages], original, cap),
                ("expanded", splits["val"][:dev_pages], set(full), cap*2)):
            manifest[name] = prepare_split(folder, data, name, pages, chars, MAX_CHARS, limit, reuse)
        if reuse:
            if saved != manifest:
                raise ValueError("Ảnh hoặc nhãn đã thay đổi")
        else:
            write_json(data / "manifest.json", manifest)
            check_data(data)
            data.rename(target)
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_data_args(cli, select_split=False)
    cli.add_argument("--work-dir", required=True, type=Path)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--mode", required=True, choices=SIZES)
    cli.add_argument("--paddle-root", type=Path, default=PADDLE_ROOT)
    prepare(**vars(cli.parse_args()))
