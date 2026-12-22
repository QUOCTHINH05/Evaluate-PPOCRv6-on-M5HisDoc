"""So sánh B2, lấy mẫu đều U và chữ hiếm R. Chỉ mốc V3.3 chọn trên dev đi tiếp."""
import argparse
import json
from pathlib import Path
from statistics import fmean

from check_freeze import LOCK, text_hash, verify_code, verify_engine
from evaluate_ar import (check_order_only, normalize, rapidfuzz_version, read_label,
                         score_page, write_csv)
from predict import digest, get_settings, read_json, write_json, write_text
from prepare_data import add_data_args, id_text, image_paths, read_splits
from v31_validate import PairedOCR, recognizer_config, sha
from v32_validate import SharedOCR
from v33_bundle import FINAL, MODELS, RESULTS, verify_training
from v33_prepare import BRANCHES, EXTENDED, SIZES, THRESHOLD, dictionaries, frequencies

MIN_GAIN = 0.5
MAX_LOW_DROP = 0.2
V32_PREDICTION = "ca3128d7f9e0fdce099f237bf4fb73a021cec052c28ea71b011b168a16f253db"
DEV_METHODS = (*FINAL[:4], *(f"{k}_raw" for k in MODELS), *MODELS)


class TrialOCR(SharedOCR):
    """Bộ nhận dạng tham chiếu của SharedOCR luôn là bản xuất B2 ở thí nghiệm này."""
    def __init__(self, settings, work):
        PairedOCR.__init__(self, settings, work / "B2")
        self.config = settings["ocr"]
        self.work = work
        # Tên nội bộ cố định của SharedOCR từ notebook 06. Đổi ngay khi trả kết quả.
        self.recognizers = {"v31": self.tuned}

    def __call__(self, path, names):
        result = super().__call__(path, names)
        result["b2_raw"] = result.pop("v31")
        return result


def settings_for_trial(device, work, exports, mode):
    lock = verify_code()
    settings = get_settings(device)
    if settings["checkpoints_sha256"] != lock["checkpoints_sha256"] or rapidfuzz_version != lock["rapidfuzz"]:
        raise ValueError("Checkpoint gốc hoặc phiên bản RapidFuzz khác bản V2")
    if mode == "full":
        verify_engine(lock, settings)
    else:
        # Pilot có thể chạy bằng Python cục bộ. Ghi phiên bản thực trong metadata.
        paddle = "paddlepaddle" if device == "cpu" and "paddlepaddle" in settings["versions"] else "paddlepaddle-gpu"
        for name in ("paddleocr", "paddlex", "opencv-contrib-python", paddle):
            expected = lock["versions"]["paddlepaddle-gpu" if name == paddle else name]
            if settings["versions"].get(name) != expected:
                raise ValueError(f"Sai phiên bản {name}")
    _, alphabet = dictionaries(work / "data")
    for name in exports:
        folder = work / "B2" if name == "B2" else work / name[0] / f"export_{name[1]}"
        if recognizer_config(folder, settings["ocr"]["text_recognition_model_name"]) != alphabet:
            raise ValueError(f"Từ điển sai tại {name}")
    return dict(**settings, exports=exports, order=lock["order"], dictionary_size=len(alphabet),
                dictionary_sha256=EXTENDED, v2_lock_sha256=text_hash(LOCK), rapidfuzz=rapidfuzz_version,
                validator_sha256=text_hash(Path(__file__)), remove_proposed=["#"])


def outputs(raw, names):
    """Giữ nguyên nhãn, native, V2 và mọi dự đoán thô. Lọc ở đầu ra của B2 và V3.3."""
    result = {key: raw[key] for key in ("native", "v2", "b2_raw")}
    result["b2"] = raw["b2_raw"].replace("#", "")
    for key in names:
        result[key + "_raw"] = raw[key]
        result[key] = raw[key].replace("#", "")
    return result


def score(ids, labels, predictions, names, counts):
    pages = []
    rare = {c for c, n in counts.items() if n < THRESHOLD}
    for page in ids:
        gt = normalize(read_label(labels / (page + ".txt")))
        row = dict(page_id=page, n=len(gt), added_gt=sum(c in counts for c in gt),
                   rare_gt=sum(c in rare for c in gt))
        for name in names:
            rec = score_page(gt, predictions[page][name])
            for field in ("ar", "s", "d", "i"):
                row[f"{name}_{field}"] = rec[field]
        pages.append(row)
    return pages


def ar(rows, model):
    return fmean(r[model + "_ar"] for r in rows)


def low_group(rows):
    # Trang có dưới 1% lượt chữ thuộc 462 lớp bổ sung. Chỉ dùng phân tích sau OCR.
    return [r for r in rows if r["added_gt"] * 100 < r["n"]]


def comparison(rows, methods, split):
    low = low_group(rows)
    table = []
    for method in methods:
        deltas = [r[method+"_ar"] - r["b2_ar"] for r in rows]
        table.append(dict(split=split, method=method, n_pages=len(rows),
                          ar_percent=f"{ar(rows, method):.6f}", delta_vs_b2_pp=f"{fmean(deltas):+.6f}",
                          low_pages=len(low), low_ar=f"{ar(low, method):.6f}" if low else "",
                          better=sum(d > 0 for d in deltas), equal=deltas.count(0),
                          worse=sum(d < 0 for d in deltas),
                          **{k: sum(r[f"{method}_{k}"] for r in rows) for k in "sdi"}))
    return table


def select(dev):
    """Khóa một ứng viên trước check. Hòa điểm ưu tiên U, sau đó ưu tiên mốc sớm."""
    low = low_group(dev)
    means = {m: ar(dev, m) for m in ("b2", *MODELS)}
    best = {branch: max((k for k in MODELS if k[0] == branch), key=means.get) for branch in BRANCHES}
    records = {}
    for m in MODELS:
        delta = means[m] - means["b2"]
        drop = ar(low, m) - ar(low, "b2") if low else None
        vs_u = means[m] - means[best["U"]]
        passed = (delta >= MIN_GAIN and drop is not None and drop >= -MAX_LOW_DROP
                  and (m.startswith("U") or vs_u > 0))
        records[m] = dict(dev_ar=means[m], delta_vs_b2_pp=delta, delta_low_pp=drop,
                          delta_vs_best_u_pp=vs_u, passed=passed)
    eligible = [m for m in MODELS if records[m]["passed"]]
    selected = max(eligible or MODELS, key=means.get)
    return dict(n_dev=len(dev), b2_ar=means["b2"], low_pages=len(low), best_per_branch=best,
                min_gain_pp=MIN_GAIN, max_low_drop_pp=MAX_LOW_DROP, candidates=records,
                selected=selected, passes_dev=bool(eligible))


def predict(pages, paths, names, work, settings, engine, hashes, predictions):
    signature = sha(json.dumps([settings, names], sort_keys=True))
    for i, page in enumerate(pages, 1):
        key = digest(paths[page])
        hashes.append(key)
        cache = work / "cache" / signature[:20] / f"{page}.json"
        if cache.exists():
            entry = read_json(cache)
            if (entry["page_id"], entry["signature"], entry["input"]) != (page, signature, key):
                raise ValueError(f"Sai nguồn cache {page}")
            raw = entry["raw"]
        else:
            if engine is None:
                engine = TrialOCR(settings, work)
            raw = engine(paths[page], names)
            write_json(cache, dict(page_id=page, signature=signature, input=key, raw=raw))
        if set(raw) != {"native", "v2", "b2_raw", *names} or not all(isinstance(s, str) for s in raw.values()):
            raise ValueError(f"Thiếu bản chép {page}")
        predictions[page] = outputs(raw, names)
        if i == 1 or i % 10 == 0 or i == len(pages):
            print(f"OCR {i}/{len(pages)} · {page}", flush=True)
    return engine


def validate(data_root, work_dir, device):
    work = work_dir.resolve()
    manifest, exports = verify_training(work)
    mode = manifest["mode"]
    counts = frequencies(work / "data")
    settings = settings_for_trial(device, work, exports, mode)
    pages = read_splits(data_root)["val"]
    _, used, _, n_dev, n_check = SIZES[mode]
    dev, check = pages[:n_dev], pages[used:used+n_check]
    ids = dev + check
    paths = image_paths(data_root, ids)
    labels = data_root / "M5HisDoc_regular/label_textline"
    out = work / "validation"
    predictions, hashes = {}, []
    engine = predict(dev, paths, MODELS, work, settings, None, hashes, predictions)
    write_text(out / "dev_predictions.jsonl", "".join(
        json.dumps(dict(page_id=p, **predictions[p]), ensure_ascii=False)+"\n" for p in dev))
    dev_rows = score(dev, labels, predictions, DEV_METHODS, counts)
    write_csv(out / "dev_pages.csv", dev_rows)
    write_csv(out / "dev_candidates.csv", comparison(dev_rows, DEV_METHODS, f"dev_{n_dev}"))
    decision = select(dev_rows)
    write_json(out / "selection.json", decision)
    selected = decision["selected"]
    print("Đã khóa trên dev", selected, "đạt điều kiện", decision["passes_dev"], flush=True)
    predict(check, paths, (selected,), work, settings, engine, hashes, predictions)
    check_order_only({"baseline": {p: predictions[p]["native"] for p in ids},
                      "proposed": {p: predictions[p]["v2"] for p in ids}})
    for p in ids:
        for suffix in ("", "_raw"):
            predictions[p]["v33"+suffix] = predictions[p][selected+suffix]
    for name in FINAL:
        write_text(out / f"{name}.jsonl", "".join(json.dumps(
            dict(page_id=p, text=predictions[p][name]), ensure_ascii=False)+"\n" for p in ids))
    rows = score(ids, labels, predictions, FINAL, counts)
    for r in rows:
        r["delta_vs_b2_pp"] = r["v33_ar"]-r["b2_ar"]
    write_csv(out / "per_page.csv", rows)
    report = (comparison(rows, FINAL, "val" if mode == "full" else "pilot")
              + comparison(rows[:n_dev], FINAL, f"dev_{n_dev}")
              + comparison(rows[n_dev:], FINAL, f"check_{n_check}"))
    write_csv(out / "comparison.csv", report)
    delta = fmean(r["delta_vs_b2_pp"] for r in rows[n_dev:])
    file_hash_raw = digest(out / "b2_raw.jsonl")
    matches = file_hash_raw == V32_PREDICTION if mode == "full" else None
    if mode == "pilot":
        provisional = "pilot"
    elif not matches:
        provisional = "review_b2"
    else:
        provisional = selected if decision["passes_dev"] and delta > 0 else "B2"
    write_json(out / "metadata.json", dict(
        **settings, mode=mode, split="val", n_pages=len(rows), input_sha256=sha("".join(hashes)),
        ids_sha256=sha(id_text(ids)), selected=selected, check_gain_pp=delta,
        matches_notebook_06=matches, provisional=provisional,
        files_sha256={name: digest(out / name) for name in RESULTS}))
    print("Mốc được lưu", selected, "| kiểm tra Δ B2", round(delta, 5), "| sơ bộ", provisional)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_data_args(cli, select_split=False)
    cli.add_argument("--work-dir", type=Path, required=True)
    cli.add_argument("--device", choices=["cpu", "gpu:0", "gpu:1"], default="gpu:0")
    validate(**vars(cli.parse_args()))
