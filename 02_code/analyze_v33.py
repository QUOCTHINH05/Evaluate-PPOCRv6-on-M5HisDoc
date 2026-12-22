"""Đối chiếu gói full 07 với mã nguồn, nhãn validation, mốc B2 và cấu hình R2 đã chốt."""
import argparse
import json
from pathlib import Path
from statistics import fmean

from analyze_v32 import paired, require
from check_freeze import CODE, text_hash, verify_code, verify_engine
from evaluate_ar import check_order_only, read_predictions, write_csv
from final_predict import check_export
from final_score import check_tables
from predict import digest, read_json, write_json
from prepare_data import PROJECT, add_data_args, id_text, image_paths, selection
from v31_validate import sha
from v33_bundle import FINAL, MODELS, RESULTS
from v33_prepare import check_data, source_files
from v33_validate import (DEV_METHODS, V32_PREDICTION, ar, comparison, low_group,
                          outputs, score, select)


def differences(rows, target, other):
    return paired([r[target + "_ar"] - r[other + "_ar"] for r in rows])


def analyze(root, work, out):
    folder = work / "validation"
    meta = read_json(folder / "metadata.json")
    verify_engine(verify_code(), meta)
    manifest, _, _, counts = check_data(work / "data")
    lock = check_export(work / "R/export_2")
    require(manifest["mode"] == meta["mode"] == "full" and meta["split"] == "val"
            and meta["selected"] == meta["provisional"] == "R2", "Cần gói full R2")
    require(not out.resolve().is_relative_to(work.resolve()), "Ghi ngoài gói gốc")
    for name in source_files():
        require(text_hash(CODE / name) == text_hash(work / "02_code" / name), name)
    for name in RESULTS:
        require(digest(folder / name) == meta["files_sha256"][name], name)
    require(meta["exports"]["R2"] == lock["export"] and
            digest(work / "R/stage_2.pdparams") == lock["export"]["best_sha256"], "R2")
    require(digest(folder / "b2_raw.jsonl") == V32_PREDICTION, "B2 khác notebook 06")
    require(digest(folder / "v33.jsonl") == lock["val_prediction_sha256"], "Dự đoán R2")

    ids, _ = selection(root, "val", None)
    images = image_paths(root, ids)
    require(meta["ids_sha256"] == sha(id_text(ids)) and
            meta["input_sha256"] == sha("".join(map(digest, images.values()))), "Sai ảnh/ID val")
    streams = {k: read_predictions(folder / (k + ".jsonl"), ids) for k in FINAL}
    check_order_only({"baseline": streams["native"], "proposed": streams["v2"]})
    pages = {p: {k: streams[k][p] for k in FINAL} for p in ids}
    lines = (folder / "dev_predictions.jsonl").read_text(encoding="utf-8").splitlines()
    dev = {r["page_id"]: r for r in map(json.loads, lines)}
    require(list(dev) == ids[:800] and len(lines) == 800, "Sai ID dev")
    for p, page in pages.items():
        for name in ("b2", "v33"):
            require(page[name] == page[name+"_raw"].replace("#", ""), p)
        if p in dev:
            raw = dict(dev[p], **{k: dev[p][k + "_raw"] for k in MODELS})
            require(outputs(raw, MODELS) == {k: dev[p][k] for k in DEV_METHODS}, p)
            require(all(page[k] == dev[p][k.replace("v33", "R2")] for k in FINAL), p)
    labels = root / "M5HisDoc_regular/label_textline"
    trials = score(ids[:800], labels, dev, DEV_METHODS, counts)
    require(select(trials) == read_json(folder / "selection.json") == lock["validation_selection"],
            "Sai quyết định chọn R2")
    rows = score(ids, labels, pages, FINAL, counts)
    for row in rows:
        row["delta_vs_b2_pp"] = row["v33_ar"] - row["b2_ar"]
    require(fmean(r["delta_vs_b2_pp"] for r in rows[800:]) == lock["check_gain_pp"] > 0,
            "Không xác nhận được mức tăng ở 200 trang cuối")
    candidates = comparison(trials, DEV_METHODS, "dev_800")
    table = (comparison(rows, FINAL, "val") + comparison(rows[:800], FINAL, "dev_800")
             + comparison(rows[800:], FINAL, "check_200"))
    check_tables(folder, {"dev_pages.csv": trials, "dev_candidates.csv": candidates,
                          "per_page.csv": rows, "comparison.csv": table})

    stats = {}
    for name in ("U", "R"):
        info = read_json(work / name / "summary.json")
        record = info["history"][-1]
        require(record["export"] == meta["exports"][name + "2"], name)
        stats[name] = dict(samples=info["sampling"], steps=record["steps"],
                           before=info["history"][0]["groups"]["rare"],
                           after=record["groups"]["rare"])
    groups = {"rare_present": [r for r in rows if r["rare_gt"]],
              "rare_absent": [r for r in rows if not r["rare_gt"]], "low": low_group(rows)}
    summary = {
        "selected": "R2", "pages": len(ids), "training": stats,
        "val_ar": {key: ar(rows, key) for key in FINAL},
        "paired_val": {k: differences(rows, "v33", k) for k in FINAL if k != "v33"},
        "paired_dev_r2_vs_u2": differences(trials, "R2", "U2"),
        "subgroups": {g: dict(n=len(rs), b2=ar(rs, "b2"), r2=ar(rs, "v33"))
                      for g, rs in groups.items()},
    }
    write_json(out / "r2_analysis.json", summary)
    write_csv(out / "dev_candidates.csv", candidates)
    print("Đã kiểm tra gói R2 và bốn bảng điểm validation.", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_data_args(cli, select_split=False)
    default_work = PROJECT / "v33" if (PROJECT / "v33").is_dir() else PROJECT / "runs/kaggle/v33"
    cli.add_argument("--work-dir", type=Path, default=default_work)
    cli.add_argument("--output", type=Path, default=PROJECT / "runs/v33_analysis")
    args = cli.parse_args()
    analyze(args.data_root, args.work_dir, args.output)
