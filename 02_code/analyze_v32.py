"""Đối chiếu gói full V3.2 từ notebook 06 và đo một phương án hậu xử lý trên validation."""
import argparse
import csv
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory

import numpy as np
from rapidfuzz.distance import Levenshtein

from check_freeze import CODE, LOCK, text_hash, verify_code, verify_engine
from evaluate_ar import (check_order_only, normalize, read_label, read_predictions,
                         score_page, write_csv)
from predict import read_json, write_json
from prepare_data import DIGESTS, PROJECT, add_data_args, image_paths, read_splits
from replay_validation import upper_bound
from v31_train import file_hash
from v31_validate import recognizer_config, sha
from v32_bundle import RESULTS, check_export, source_files
from v32_prepare import ANCHOR, EXTENDED, dictionaries, source_hash
from v32_validate import BASE, CANDIDATES, FINAL, comparison, score, select


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_package(work):
    meta = read_json(work / "validation/metadata.json")
    data = work / "data"
    manifest = read_json(data / "manifest.json")
    old, extended = dictionaries(data)
    lock = verify_code()
    verify_engine(lock, meta)
    require(meta["mode"] == "full" and meta["n_pages"] == 1000 and meta["split"] == "val"
            and meta["ids_sha256"] == DIGESTS["val"] and meta["order"] == lock["order"]
            and meta["v2_lock_sha256"] == text_hash(LOCK)
            and meta["v32_dictionary_sha256"] == EXTENDED
            and meta["validator_sha256"] == text_hash(CODE / "v32_validate.py"),
            "Thiết lập khác lần validation đầy đủ của V3.2")
    for name in source_files():
        require(text_hash(CODE / name) == text_hash(work / "02_code" / name), name)
    require(set(meta["files_sha256"]) == set(RESULTS), "Sai danh sách kết quả")
    for name, checksum in meta["files_sha256"].items():
        require(file_hash(work / "validation" / name) == checksum, name)
    require(file_hash(data / "candidates.csv") == manifest["candidates_sha256"]
            and source_hash() == manifest["source_sha256"], "Sai danh sách chữ hoặc mã train")
    for branch in ("A", "B"):
        report = read_json(work / branch / "summary.json")
        spec = report["spec"]
        require(spec["branch"] == branch and spec["anchor_sha256"] == ANCHOR
                and spec["manifest_sha256"] == file_hash(data / "manifest.json"), branch)
        for i in (1, 2):
            record = report["history"][i]
            require(record["export"] == meta["exports"][f"{branch}{i}"]
                    and record["sha256"] == record["export"]["best_sha256"], branch)
    chosen = meta["selected"]
    require(chosen in ("B1", "B2"), "Sai tên checkpoint")
    export = work / "B" / f"export_{chosen[1]}"
    checkpoint = work / "B" / f"stage_{chosen[1]}.pdparams"
    require(check_export(export, file_hash(checkpoint)) == meta["exports"][chosen]
            and recognizer_config(export, meta["ocr"]["text_recognition_model_name"]) == extended,
            "Checkpoint, mô hình suy luận hoặc từ điển không khớp")
    return meta, set(extended), set(extended) - set(old)


def verify_scores(folder, labels, ids, predictions, chosen):
    scores = score(ids, labels, predictions, FINAL)
    for row in scores:
        row["delta_vs_v31_pp"] = row["v32_ar"] - row["v31_ar"]
    report = (comparison(scores, FINAL, "val") + comparison(scores[:800], FINAL, "dev_800")
              + comparison(scores[800:], FINAL, "check_200"))
    # ZIP chỉ có dự đoán của mốc được chọn. Với các mốc khác, kiểm tra từ S/D/I.
    with (folder / "dev_pages.csv").open(encoding="utf-8-sig", newline="") as stream:
        dev = list(csv.DictReader(stream))
    require(len(dev) == 800, "Thiếu trang dev")
    methods = (*BASE, *CANDIDATES)
    for raw, page in zip(dev, scores[:800], strict=True):
        for key in raw.keys() - {"page_id"}:
            raw[key] = (float if key.endswith("_ar") else int)(raw[key])
        for key, value in page.items():
            if key != "delta_vs_v31_pp":
                require(raw[key.replace("v32_", chosen + "_")] == value, f"Sai {page['page_id']}/{key}")
        for m in methods:
            edits = sum(raw[f"{m}_{k}"] for k in "sdi")
            require(raw[m + "_ar"] == 100 * (1 - edits / raw["n"]), f"AR sai cho {m}")
    decision = select(dev)
    require(decision == read_json(folder / "selection.json")
            and chosen == f"B{decision['B']['stage']}", "Kết quả chọn checkpoint không khớp")
    with TemporaryDirectory() as tmp:
        for name, values in (("per_page.csv", scores), ("comparison.csv", report),
                             ("dev_candidates.csv", comparison(dev, methods, "dev_800"))):
            path = Path(tmp) / name
            write_csv(path, values)
            require(path.read_bytes() == (folder / name).read_bytes(), f"Chấm lại khác {name}")
    return scores, dev


def suppress_hash(prediction):
    """Phương án hậu xử lý riêng cho đầu ra đề xuất, không dùng khi đọc nhãn."""
    return prediction.replace("#", "")


def candidate(meta):
    """Cấu hình đề xuất để xem xét trước test, không thay đổi cấu hình đã chốt của V2."""
    chosen = meta["selected"]
    return {
        "status": "validation_candidate",
        "protocol": "B", "model": "PP-OCRv6_medium_rec", "branch": chosen,
        "export_relative_to_v32": f"B/export_{chosen[1]}",
        "checkpoint": meta["exports"][chosen],
        "dictionary_sha256": meta["v32_dictionary_sha256"],
        "dictionary_size": meta["v32_dictionary_size"],
        "baseline_weights": meta["checkpoints_sha256"],
        "ocr": meta["ocr"], "order_proposed": meta["order"],
        "baseline_order": "native", "postprocess_proposed": {"remove": ["#"]},
        "versions": meta["versions"], "rapidfuzz": meta["rapidfuzz"],
        "validation_prediction_sha256_before_filter": meta["files_sha256"]["v32.jsonl"],
    }


def paired(values):
    values = np.array(values, dtype=float)
    rng = np.random.default_rng(14)
    replicates = np.concatenate([rng.choice(values, (500, len(values))).mean(axis=1) for _ in range(20)])
    return dict(n=len(values), delta_pp=fmean(values), median_pp=median(values),
                better=int(sum(values > 0)), equal=int(sum(values == 0)), worse=int(sum(values < 0)),
                ci95_pp=np.percentile(replicates, [2.5, 97.5]).tolist())


def analyze(data_root, work_dir, output):
    work, out = work_dir.resolve(), output.resolve()
    require(not out.is_relative_to(work), "Lưu phân tích ngoài gói gốc")
    meta, alphabet, added = check_package(work)
    ids = read_splits(data_root)["val"]
    paths = image_paths(data_root, ids)
    require(sha("".join(file_hash(p) for p in paths.values())) == meta["input_sha256"], "Sai ảnh val")
    folder = work / "validation"
    labels = data_root / "M5HisDoc_regular/label_textline"
    preds = {m: read_predictions(folder / f"{m}.jsonl", ids) for m in FINAL}
    check_order_only({"baseline": preds["native"], "proposed": preds["v2"]})
    pages = {p: {m: preds[m][p] for m in FINAL} for p in ids}
    scores, dev = verify_scores(folder, labels, ids, pages, meta["selected"])
    diagnostics = []
    for i, (p, row) in enumerate(zip(ids, scores, strict=True)):
        gt = normalize(read_label(labels / f"{p}.txt"))
        a, b = (normalize(pages[p][m]) for m in ("v31", "v32"))
        total = sum(c in added for c in gt)
        missed = sum(op.tag != "insert" and gt[op.src_pos] in added for op in Levenshtein.editops(gt, b))
        filtered = score_page(gt, suppress_hash(pages[p]["v32"]))
        diagnostics.append(dict(
            page_id=p, split="dev_800" if i < 800 else "check_200", n=len(gt),
            v31_chars=len(a), v32_chars=len(b), v2_ar=row["v2_ar"], v31_ar=row["v31_ar"],
            v32_ar=row["v32_ar"], delta_pp=row["delta_vs_v31_pp"],
            **{"delta_" + k: row["v32_"+k] - row["v31_"+k] for k in "sdi"},
            new_gt=total, new_pred=sum(c in added for c in b), new_matches=total-missed,
            oov_remaining=sum(c not in alphabet for c in gt), gt_hash=gt.count("#"),
            v31_hash=a.count("#"), v32_hash=b.count("#"), v32_reorder_upper=upper_bound(gt, b),
            **{"filtered_"+k: filtered[k] for k in ("s", "d", "i", "ar")},
            filter_gain_pp=filtered["ar"] - row["v32_ar"]))
    summary = {"selected": meta["selected"], "weights": meta["exports"][meta["selected"]],
               "dev_B2_vs_A2": paired([r["B2_ar"]-r["A2_ar"] for r in dev]),
               "dev_B2_vs_B1": paired([r["B2_ar"]-r["B1_ar"] for r in dev])}
    for key, group in (("dev_800", diagnostics[:800]), ("check_200", diagnostics[800:]),
                       ("val", diagnostics)):
        summary[key] = {
            "v32_vs_v31": paired([r["delta_pp"] for r in group]),
            "filtered_vs_v32": paired([r["filter_gain_pp"] for r in group]),
            "ar": {k: fmean(r[k+"_ar"] for r in group) for k in ("v2", "v31", "v32", "filtered")},
            "filtered_edits": {k: sum(r["filtered_"+k] for r in group) for k in "sdi"}}
        print(key, summary[key]["ar"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "diagnostics.csv", diagnostics)
    write_json(out / "audit.json", summary)
    write_json(out / "candidate.json", candidate(meta))
    for f in ("comparison.csv", "dev_candidates.csv", "selection.json"):
        (out / f).write_bytes((folder / f).read_bytes())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_data_args(cli, select_split=False)
    default_work = PROJECT / "v32" if (PROJECT / "v32").is_dir() else PROJECT / "runs/kaggle/v32"
    cli.add_argument("--work-dir", type=Path, default=default_work)
    cli.add_argument("--output", type=Path, default=PROJECT / "runs/v32_analysis")
    analyze(**vars(cli.parse_args()))
