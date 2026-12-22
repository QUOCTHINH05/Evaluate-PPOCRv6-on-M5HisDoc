"""V3.2 · Xác minh hai nhánh, sao lưu sau train hoặc đóng gói bản B đã chọn."""
import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from check_freeze import CODE, text_hash, verify_code
from predict import read_json
from v31_bundle import EXPORT, source_files as previous_files
from v31_prepare import ALPHABET_SHA256
from v31_train import file_hash
from v32_prepare import (ANCHOR, BRANCHES, EXTENDED, SIZES, STAGES, dictionaries,
                         source_hash)

RESULTS = ("comparison.csv", "per_page.csv", "dev_candidates.csv", "dev_pages.csv",
           "selection.json", "native.jsonl", "v2.jsonl", "v31.jsonl", "v32.jsonl")


def source_files():
    return [*previous_files(), "v32_prepare.py", "v32_train.py", "v32_validate.py", "v32_bundle.py"]


def export_paths(prefix):
    return [f"{prefix}/{name}" for name in (*EXPORT, "source.json")]


def common_paths():
    return ["data/manifest.json", "data/dictionary.txt", "data/candidates.csv",
            "A/summary.json", "B/summary.json"]


def stage_paths(branch, stage):
    return [f"{branch}/stage_{stage}.pdparams", *export_paths(f"{branch}/export_{stage}")]


def training_paths():
    files = common_paths() + export_paths("v31")
    for branch in BRANCHES:
        for stage in STAGES:
            files.extend(stage_paths(branch, stage))
    return files


def check_export(folder, checkpoint):
    exported = read_json(folder / "source.json")
    if (exported["best_sha256"] != checkpoint or set(exported["files"]) != set(EXPORT)
            or any(file_hash(folder / f) != exported["files"][f] for f in EXPORT)):
        raise ValueError(f"SHA-256 bản xuất không khớp {folder}")
    return exported


def verify_training(work):
    verify_code()
    data = work / "data"
    dictionaries(data)
    meta = read_json(data / "manifest.json")
    if (meta["version"] != "V3.2" or meta["source_sha256"] != source_hash()
            or meta["anchor_sha256"] != ANCHOR or meta["alphabet_sha256"] != EXTENDED
            or meta["candidates_sha256"] != file_hash(data / "candidates.csv")):
        raise ValueError("Thông tin bộ dòng V3.2 không khớp")
    exports = {"v31": check_export(work / "v31", ANCHOR)}
    control = None
    for branch in BRANCHES:
        folder = work / branch
        report = read_json(folder / "summary.json")
        spec, hist = report["spec"], report["history"]
        if (spec["branch"] != branch or spec["version"] != "V3.2" or spec["mode"] != meta["mode"]
                or spec["source_sha256"] != meta["source_sha256"] or spec["anchor_sha256"] != ANCHOR
                or spec["manifest_sha256"] != file_hash(data / "manifest.json")
                or spec["alphabet_sha256"] != (ALPHABET_SHA256 if branch == "A" else EXTENDED)
                or [r["stage"] for r in hist] != [0, *STAGES]):
            raise ValueError(f"Thông số nhánh {branch} không khớp dữ liệu")
        budget = {k: spec[k] for k in ("stages", "stage_steps", "lr", "batch_size", "seed", "update_bn",
                                       "dev_lines", "novel_lines", "revision", "paddle", "device")}
        if control is not None and budget != control:
            raise ValueError("Hai nhánh khác ngân sách hoặc điều kiện chạy")
        control = budget
        for stage in STAGES:
            record = hist[stage]
            digest = file_hash(folder / f"stage_{stage}.pdparams")
            if (digest == ANCHOR or record["sha256"] != digest
                    or record["steps"] != spec["stage_steps"] * stage):
                raise ValueError(f"Sai checkpoint {branch}{stage}")
            exp = check_export(folder / f"export_{stage}", digest)
            if record["export"] != exp:
                raise ValueError("Nhầm bản xuất giữa các mốc")
            exports[f"{branch}{stage}"] = exp
    return meta, exports


def restore(source, work, mode):
    """Không giải nén mã thực thi, không nạp pickle từ gói khôi phục để chấm."""
    if work.exists():
        verify_training(work)
        if read_json(work / "data/manifest.json")["mode"] != mode:
            raise ValueError("Sai chế độ gói đã khôi phục")
        return
    work.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work.parent) as tmp:
        folder = Path(tmp) / "restored"
        paths = training_paths()
        for name in paths:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            for name in paths:
                shutil.copyfile(source / name, folder / name)
        else:
            with zipfile.ZipFile(source) as z:
                for name in paths:
                    with z.open(name) as inp, (folder / name).open("wb") as out:
                        shutil.copyfileobj(inp, out)
        manifest, _ = verify_training(folder)
        if manifest["mode"] != mode:
            raise ValueError("MODE khác gói đã khôi phục")
        folder.rename(work)


def bundle(work, output, training_only=False):
    if output.suffix.lower() != ".zip":
        raise ValueError("--output cần đuôi .zip")
    manifest, exports = verify_training(work)
    if training_only:
        paths = training_paths()
    else:
        info = read_json(work / "validation/metadata.json")
        chosen = read_json(work / "validation/selection.json")
        stage = chosen["B"]["stage"]
        if (stage not in STAGES or info["exports"] != exports or info["mode"] != manifest["mode"]
                or info["n_pages"] != sum(SIZES[manifest["mode"]][-2:])
                or info["validator_sha256"] != text_hash(CODE / "v32_validate.py")
                or info["order"] != verify_code()["order"] or set(info["files_sha256"]) != set(RESULTS)):
            raise ValueError("Kết quả validation không khớp hai nhánh")
        for f, h in info["files_sha256"].items():
            if file_hash(work / "validation" / f) != h:
                raise ValueError(f"Sai SHA-256 {f}")
        paths = [*common_paths(), *stage_paths("B", stage),
                 *(f"validation/{f}" for f in (*RESULTS, "metadata.json"))]
    members = {p: work / p for p in paths}
    members.update({f"02_code/{p}": CODE / p for p in source_files()})
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "result.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for name, file in members.items():
                z.write(file, name)
        with zipfile.ZipFile(path) as z:
            for name, file in members.items():
                with z.open(name) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != file_hash(file):
                        raise ValueError(f"Sai SHA-256 trong ZIP tại {name}")
        path.replace(output)
    print(output, f"{output.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work-dir", required=True, type=Path)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--restore", type=Path)
    cli.add_argument("--mode", choices=SIZES)
    cli.add_argument("--training-only", action="store_true")
    args = cli.parse_args()
    if args.restore:
        if not args.mode:
            cli.error("--restore cần --mode")
        restore(args.restore, args.work_dir, args.mode)
    else:
        bundle(args.work_dir, args.output, args.training_only)
