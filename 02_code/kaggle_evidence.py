"""Chuẩn bị ảnh và mô hình, kiểm tra và đóng gói minh chứng notebook 08."""
import argparse
import hashlib
import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean

from predict import CONFIGS, digest, read_json, write_json, write_text
from prepare_data import DIGESTS, PROJECT, id_text, image_paths, read_splits

MODEL = CONFIGS.parent / "models/r2"
ARCHIVES = ("SN14_R2_inference.zip", "SN14_v33_full.zip")


def discover(source):
    """Tìm dữ liệu và mô hình, không duyệt các thư mục ảnh, nhãn hay cache."""
    datasets, models = [], []
    for current, dirs, files in os.walk(source):
        here = Path(current)
        if "split_test.txt" in files and "M5HisDoc_regular" in dirs:
            datasets.append(here)
        dirs[:] = [d for d in dirs if d not in {"M5HisDoc_regular", "M5HisDoc_hard", ".cache", "cache"}]
        if "inference.pdiparams" in files:
            models.append(here)
        models.extend(here / f for f in ARCHIVES if f in files)
    return sorted(datasets), sorted(models)


def export_bytes(source, checksums):
    """Chỉ đọc ba tệp suy luận. Không giải nén mã, dự đoán hay checkpoint train."""
    if source.is_dir():
        for folder in [source, source / "R/export_2", source / "02_code/models/r2", source / "r2"]:
            if all((folder / n).is_file() for n in checksums):
                if all(digest(folder / n) == h for n, h in checksums.items()):
                    return {n: (folder / n).read_bytes() for n in checksums}
    elif source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as z:
            for name in z.namelist():
                if name.split("/")[-1] != "inference.pdiparams":
                    continue
                prefix = name[:-len("inference.pdiparams")]
                if not all(prefix+n in z.NameToInfo for n in checksums):
                    continue
                if any(z.getinfo(prefix+n).file_size > 100_000_000 for n in checksums):
                    continue
                files = {n: z.read(prefix+n) for n in checksums}
                if all(hashlib.sha256(files[n]).hexdigest() == h for n, h in checksums.items()):
                    return files
    return None


def prepare(inputs, data, source):
    datasets, candidates = discover(inputs) if data is None or source is None else ([], [])
    if data is None:
        if len(datasets) != 1:
            raise ValueError(f"Đặt DATA_ROOT tới thư mục chứa split_test.txt. Tìm thấy {datasets}")
        data = datasets[0]
    ids = read_splits(data)["test"]
    image_paths(data, ids)
    if not (data / "M5HisDoc_regular/label_textline").is_dir():
        raise FileNotFoundError("Thiếu thư mục label_textline để chấm sau khi OCR")
    checksums = read_json(CONFIGS / "r2.json")["export"]["files"]
    for candidate in ([source] if source else candidates):
        files = export_bytes(candidate, checksums)
        if files:
            break
    else:
        raise ValueError("Không tìm thấy đúng R2. Gắn SN14_v33_full.zip hoặc SN14_R2_inference.zip, "
                         "hoặc đặt R2_SOURCE tới thư mục R/export_2 chứa đủ ba tệp inference.*.")
    MODEL.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (MODEL / name).write_bytes(content)
    write_text(PROJECT / "01_data/test_ids.txt", id_text(ids))
    write_json(PROJECT / "inputs.json", {"data": str(data.resolve()), "model": str(candidate)})
    print("Đã xác minh ba split và", len(ids), "ảnh test R.", data)
    print("R2 khớp SHA-256 của bản đã chọn trên validation.", candidate)
    print("Trọng số R2", checksums["inference.pdiparams"])


def summary(rows, texts):
    scores = {}
    for key, title in (("baseline", "PP-OCRv6 gốc"), ("proposed", "V2"), ("r2", "V3.3 R2")):
        scores[key] = dict(method=title, pages=len(rows),
                           ar_percent=fmean(r[key+"_ar"] for r in rows),
                           empty=sum(not s.strip() for s in texts[key].values()),
                           **{f: sum(r[key+"_"+f] for r in rows) for f in "sdi"})
    pairs = {}
    for a, b in (("proposed", "baseline"), ("r2", "proposed"), ("r2", "baseline")):
        deltas = [r[a+"_ar"] - r[b+"_ar"] for r in rows]
        pairs[a+"_vs_"+b] = dict(delta_pp=fmean(deltas), better=sum(v > 0 for v in deltas),
                                 equal=deltas.count(0), worse=sum(v < 0 for v in deltas))
    return scores, pairs


def bundle(root, members, destination):
    """Chỉ lấy tệp trong danh sách cho phép, kiểm tra lại ZIP trước khi công bố."""
    hashes = {name: digest(root / name) for name in members}
    tmp = destination.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in hashes:
            z.write(root / name, name)
        z.writestr("manifest.json", json.dumps(hashes, sort_keys=True, indent=2) + "\n")
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() or set(z.namelist()) != set(hashes) | {"manifest.json"}:
            raise ValueError("ZIP kết quả thiếu tệp hoặc không đọc được")
        for name, checksum in hashes.items():
            if hashlib.sha256(z.read(name)).hexdigest() != checksum:
                raise ValueError(f"ZIP sai SHA-256 ở {name}")
    tmp.replace(destination)


def finish(data, destination):
    from check_freeze import verify_code, verify_engine, verify_run
    from final_predict import FILES, check_export
    from final_score import evaluate

    lock = verify_code()
    check_export(MODEL)
    verify_run(lock)
    predictions = [PROJECT / "03_predictions" / name for name in FILES.values()]
    checksums = {k: digest(p) for k, p in zip(FILES, predictions)}
    record = read_json(PROJECT / "04_results/timing.json")
    if record["predictions_sha256"] != checksums:
        raise ValueError("Các JSONL đã thay đổi sau bước dự đoán")
    for path in predictions:
        meta = read_json(path.with_suffix(".meta.json"))
        verify_engine(lock, meta)
        if (meta["ids_sha256"] != DIGESTS["test"] or meta["n_pages"] != 1000
                or meta["paired_outputs_sha256"] != checksums):
            raise ValueError(f"Sai danh sách hoặc mã băm dự đoán tại {path.name}")

    # Đọc lại cả ba JSONL và chấm độc lập lần hai, đối chiếu từng ô của hai CSV.
    tables, texts = evaluate(data, PROJECT, "test")
    scores, pairs = summary(tables["per_page.csv"], texts)
    run = dict(protocol="B", split="M5HisDoc-R/test", device="gpu:0",
               verified_utc=datetime.now(timezone.utc).isoformat(),
               gpu=(PROJECT / "logs/gpu-info.log").read_text(encoding="utf-8").strip(),
               versions={**meta["versions"], "rapidfuzz": lock["rapidfuzz"]},
               input_sha256=meta["input_sha256"], ids_sha256=DIGESTS["test"],
               scores=scores, differences=pairs, **record)
    write_json(PROJECT / "04_results/summary.json", run)
    sources = read_json(PROJECT / "sources.json")
    for name, checksum in sources.items():
        if digest(PROJECT / "02_code" / name) != checksum:
            raise ValueError(f"Mã thay đổi sau khi khôi phục notebook: {name}")
    members = ["01_data/test_ids.txt", *("02_code/"+name for name in sources),
               "04_results/comparison.csv", "04_results/per_page.csv", "04_results/summary.json",
               "logs/gpu-info.log", "logs/gpu-check.log", "logs/check_freeze.log", "logs/final_score.log"]
    for p in predictions:
        members.extend("03_predictions/"+f.name for f in (p, p.with_suffix(".meta.json")))
    members.extend("logs/"+p.name for p in sorted((PROJECT / "logs").glob("predict-*.log")))
    bundle(PROJECT, members, destination)
    print("Đã chấm lại đủ 1.000 trang, đối chiếu ba JSONL, hai CSV và xác minh ZIP.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["prepare", "finish"])
    cli.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    cli.add_argument("--data-root", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.step == "prepare":
        prepare(args.inputs, args.data_root, args.source)
    else:
        if args.output is None or args.data_root is None:
            cli.error("finish cần --output và --data-root")
        finish(args.data_root, args.output)
