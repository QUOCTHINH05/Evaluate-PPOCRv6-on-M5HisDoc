"""Đóng gói checkpoint tốt nhất, bản xuất, thông số và kết quả validation của V3.1."""

import argparse
import hashlib
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from check_freeze import CODE, FILES, LOCK, text_hash, verify_code
from predict import digest, read_json
from prepare_data import DIGESTS, SIZES
from v31_fetch import REVISION, WEIGHTS_SHA256

EXPORT = ("inference.json", "inference.yml", "inference.pdiparams")
RESULTS = ("native.jsonl", "v2.jsonl", "v31.jsonl", "per_page.csv", "comparison.csv")


def source_files():
    """Cùng một danh sách cho notebook Kaggle và gói kết quả."""
    return [*FILES, "configs/frozen.json", "v31_fetch.py", "v31_prepare.py",
            "v31_train.py", "v31_validate.py", "v31_bundle.py"]


def check_sources(record, key, script):
    if key in record and record[key] != text_hash(CODE / script):
        raise ValueError(f"{script} đã thay đổi từ lúc chạy")


def artifacts(work, limit, training_only):
    """Chỉ trả về tên tệp đã duyệt. Không lấy đường dẫn tùy ý từ JSON hay quét thư mục."""
    lock = verify_code()
    manifest = read_json(work / "data/manifest.json")
    summary = read_json(work / "training/summary.json")
    spec, best = summary["spec"], summary["best"]
    if (spec["version"] != "V3.1" or manifest["version"] != "V3.1"
            or spec["revision"] != REVISION or spec["weights_sha256"] != WEIGHTS_SHA256
            or spec["alphabet_sha256"] != manifest["alphabet_sha256"]):
        raise ValueError("Sai phiên bản, checkpoint đầu vào hoặc từ điển V3.1")
    check_sources(spec, "trainer_sha256", "v31_train.py")
    check_sources(manifest, "prepare_sha256", "v31_prepare.py")
    trained = [r for r in summary["history"] if r["epoch"] > 0]
    if not trained or best != max(trained, key=lambda r: r["dev_line_ar"]):
        raise ValueError("Checkpoint không khớp lịch sử chọn mô hình")
    checkpoint = f"epoch_{best['epoch']:02d}.pdparams"
    if best["checkpoint"] != checkpoint or best["sha256"] == spec["weights_sha256"]:
        raise ValueError("Sai checkpoint đã tinh chỉnh")
    source = read_json(work / "export/source.json")
    if (source != summary["export"] or source["best_sha256"] != best["sha256"]
            or set(source["files"]) != set(EXPORT)):
        raise ValueError("Bản xuất không khớp checkpoint tốt nhất")
    expected = {
        "data/manifest.json": spec["manifest_sha256"],
        "training/summary.json": digest(work / "training/summary.json"),
        f"training/{checkpoint}": best["sha256"],
        "export/source.json": digest(work / "export/source.json"),
        **{f"export/{f}": source["files"][f] for f in EXPORT},
    }
    if training_only:
        return expected
    folder = f"validation/val_{limit or 'all'}"
    meta = read_json(work / folder / "metadata.json")
    count = limit or SIZES["val"]
    if (meta["split"] != "val" or meta["n_pages"] != count
            or (count == SIZES["val"] and meta["ids_sha256"] != DIGESTS["val"])
            or meta["v31_export_sha256"] != source["files"]
            or meta["dictionary_sha256"] != spec["alphabet_sha256"]
            or meta["checkpoints_sha256"] != lock["checkpoints_sha256"]
            or meta["order"] != lock["order"] or meta["v2_lock_sha256"] != text_hash(LOCK)
            or set(meta["files_sha256"]) != set(RESULTS)):
        raise ValueError("Kết quả validation không khớp bản xuất, cấu hình V2 hoặc số trang")
    check_sources(meta, "validator_sha256", "v31_validate.py")
    expected[f"{folder}/metadata.json"] = digest(work / folder / "metadata.json")
    expected.update({f"{folder}/{f}": meta["files_sha256"][f] for f in RESULTS})
    return expected


def bundle(work, output, limit=None, training_only=False):
    if limit is not None and not 1 <= limit <= SIZES["val"]:
        raise ValueError("--limit phải nằm trong 1..1000")
    if output.suffix.lower() != ".zip":
        raise ValueError("--output phải là tệp .zip")
    work = work.resolve()
    expected = artifacts(work, limit, training_only)
    members = {name: work / name for name in expected}
    members.update({f"02_code/{name}": CODE / name for name in source_files()})
    for name, path in members.items():
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"Cần tệp thường, không qua liên kết tại {path}")
        if name not in expected:
            expected[name] = digest(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".v31-") as temp:
        stage = Path(temp) / "result.zip"
        with zipfile.ZipFile(stage, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for name, path in members.items():
                archive.write(path, name)
        # Đọc lại luồng từng tệp để kiểm tra cả CRC của ZIP và SHA-256 trước khi công bố.
        with zipfile.ZipFile(stage) as archive:
            if archive.namelist() != list(members):
                raise ValueError("Thiếu hoặc thừa tệp trong ZIP")
            for name, checksum in expected.items():
                with archive.open(name) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                        raise ValueError(f"Sai SHA-256 của {name}")
        stage.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Cùng giới hạn đã truyền cho v31_validate.py")
    parser.add_argument("--training-only", action="store_true", help="Đóng gói trước khi chấm validation")
    args = parser.parse_args()
    print(bundle(args.work_dir, args.output, args.limit, args.training_only))


if __name__ == "__main__":
    main()
