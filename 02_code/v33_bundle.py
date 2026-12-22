"""Gói dự phòng và kết quả V3.3. Không đưa ảnh, nhãn hay trạng thái Adam vào ZIP."""
import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from check_freeze import CODE, text_hash, verify_code
from predict import read_json
from v31_train import file_hash
from v32_bundle import check_export, export_paths, stage_paths
from v33_prepare import B2, BRANCHES, SIZES, STAGES, check_data, source_files
from v33_train import MAX_REPEATS

MODELS = tuple(f"{branch}{stage}" for branch in BRANCHES for stage in STAGES)
FINAL = ("native", "v2", "b2_raw", "b2", "v33_raw", "v33")
RESULTS = ("selection.json", "dev_candidates.csv", "dev_pages.csv", "dev_predictions.jsonl",
           "comparison.csv", "per_page.csv", *(f"{name}.jsonl" for name in FINAL))


def paths(selected=None):
    members = ["data/manifest.json", "data/dictionary.txt", "data/candidates.csv",
               "U/summary.json", "R/summary.json"]
    if selected is not None:
        if selected not in MODELS:
            raise ValueError("Mốc V3.3 không hợp lệ")
        return [*members, *stage_paths(selected[0], selected[1]),
                *(f"validation/{p}" for p in (*RESULTS, "metadata.json"))]
    members.extend(export_paths("B2"))
    for name in MODELS:
        members.extend(stage_paths(name[0], name[1]))
    return members


def verify_training(work):
    verify_code()
    info, *_ = check_data(work / "data")
    exports = {"B2": check_export(work / "B2", B2)}
    budget = None
    for branch in BRANCHES:
        folder = work / branch
        report = read_json(folder / "summary.json")
        spec, hist, stats = report["spec"], report["history"], report["sampling"]
        if (spec["version"] != "V3.3" or spec["branch"] != branch or spec["mode"] != info["mode"]
                or spec["anchor_sha256"] != B2 or spec["source_sha256"] != info["source_sha256"]
                or spec["alphabet_sha256"] != info["alphabet_sha256"]
                or spec["manifest_sha256"] != file_hash(work / "data/manifest.json")
                or [h["stage"] for h in hist] != [0, *STAGES]
                or stats["samples"] != spec["batch_size"]*spec["stage_steps"]*len(STAGES)
                or stats["max_repeats"] > (1 if branch == "U" else MAX_REPEATS)):
            raise ValueError(f"Sai cấu hình hoặc dữ liệu nhánh {branch}")
        shared = {key: value for key, value in spec.items() if key != "branch"}
        if budget is not None and budget != shared:
            raise ValueError("Hai nhánh phải có cùng cấu hình và số bước")
        budget = shared
        for stage in STAGES:
            record = hist[stage]
            digest = file_hash(folder / f"stage_{stage}.pdparams")
            if (digest == B2 or digest != record["sha256"] or record["steps"] != spec["stage_steps"]*stage):
                raise ValueError(f"Sai checkpoint {branch}{stage}")
            exported = check_export(folder / f"export_{stage}", digest)
            if record["export"] != exported:
                raise ValueError("Sai bản xuất so với lịch sử train")
            exports[f"{branch}{stage}"] = exported
    return info, exports


def restore(source, work, mode):
    if work.exists():
        info, _ = verify_training(work)
    else:
        work.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=work.parent) as tmp:
            folder = Path(tmp) / "restore"
            for member in paths():
                (folder / member).parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                for member in paths():
                    shutil.copyfile(source / member, folder / member)
            else:
                with zipfile.ZipFile(source) as archive:
                    for member in paths():
                        with archive.open(member) as inp, (folder / member).open("wb") as out:
                            shutil.copyfileobj(inp, out)
            info, _ = verify_training(folder)
            if info["mode"] != mode:
                raise ValueError("MODE khác gói dự phòng")
            folder.rename(work)
    if info["mode"] != mode:
        raise ValueError("MODE khác gói dự phòng")
    print("Đã xác minh bản sao sau huấn luyện", work)


def bundle(work, output, training_only=False):
    if output.suffix.lower() != ".zip":
        raise ValueError("Đầu ra cần là ZIP")
    manifest, exports = verify_training(work)
    selected = None
    if not training_only:
        directory = work / "validation"
        meta = read_json(directory / "metadata.json")
        decision = read_json(directory / "selection.json")
        selected = decision["selected"]
        if (selected not in MODELS or selected != meta["selected"] or meta["exports"] != exports
                or meta["mode"] != manifest["mode"] or meta["split"] != "val"
                or meta["n_pages"] != sum(SIZES[manifest["mode"]][-2:])
                or meta["validator_sha256"] != text_hash(CODE / "v33_validate.py")
                or meta["order"] != verify_code()["order"] or set(meta["files_sha256"]) != set(RESULTS)):
            raise ValueError("Kết quả validation không khớp cấu hình")
        for f, h in meta["files_sha256"].items():
            if file_hash(directory / f) != h:
                raise ValueError(f"Sai SHA-256 {f}")
    members = {p: work / p for p in paths(selected)}
    members.update({f"02_code/{p}": CODE / p for p in source_files()})
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "result.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for member, file in members.items():
                z.write(file, member)
        with zipfile.ZipFile(path) as z:
            for name, file in members.items():
                with z.open(name) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != file_hash(file):
                        raise ValueError(f"Sai SHA-256 trong ZIP {name}")
        path.replace(output)
    print(output, f"{output.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work-dir", type=Path, required=True)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--restore", type=Path)
    cli.add_argument("--mode", choices=SIZES)
    cli.add_argument("--training-only", action="store_true")
    args = cli.parse_args()
    if args.restore:
        if not args.mode:
            cli.error("--restore cần --mode")
        restore(args.restore, args.work_dir, args.mode)
    else:
        bundle(args.work_dir, args.output, args.training_only)
