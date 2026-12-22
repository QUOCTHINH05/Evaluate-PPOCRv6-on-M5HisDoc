"""Chọn mốc V3.2 trên 800 trang dev, sau đó xác nhận trên 200 trang còn lại."""
import argparse
import json
from pathlib import Path
from statistics import fmean

from check_freeze import text_hash
from evaluate_ar import check_order_only, normalize, read_label, score_page, write_csv
from predict import digest, extract_regions, read_json, transcribe, write_json, write_text
from prepare_data import add_data_args, id_text, image_paths, read_splits
from v31_validate import (PairedOCR, read_crops, recognizer_config, settings_for, sha)
from v32_bundle import RESULTS, verify_training
from v32_prepare import BRANCHES, SIZES, STAGES, dictionaries

BASE = ("native", "v2", "v31")
FINAL = (*BASE, "v32")
CANDIDATES = tuple(f"{b}{s}" for b in BRANCHES for s in STAGES)


class SharedOCR(PairedOCR):
    """Một lượt phát hiện và cắt ảnh, so sánh các bộ nhận dạng trên cùng vùng."""
    def __init__(self, settings, work):
        super().__init__(settings, work / "v31")
        self.config = settings["ocr"]
        self.work = work
        self.recognizers = {"v31": self.tuned}

    def get_recognizer(self, name):
        from paddleocr import TextRecognition
        if name not in self.recognizers:
            folder = self.work / name[0] / f"export_{name[1]}"
            options = {k: self.config[k] for k in ("device", "enable_mkldnn", "cpu_threads")
                       if k in self.config}
            rec = TextRecognition(model_name=self.config["text_recognition_model_name"],
                                  model_dir=str(folder), **options)
            if Path(rec.paddlex_predictor.model_dir).resolve() != folder.resolve():
                raise RuntimeError(f"PaddleX nạp nhầm mô hình {name}")
            self.recognizers[name] = rec
        return self.recognizers[name]

    def __call__(self, path, names):
        result, = self.original.predict(input=str(path))
        regions = extract_regions(result.json)
        polys = result["rec_polys"]
        if len(polys) != len(result["dt_polys"]) or len(polys) != len(regions["rec_texts"]):
            raise ValueError("Số vùng không khớp detector")
        crops = list(self.crop(result["doc_preprocessor_res"]["output_img"], polys)) if len(polys) else []
        if len(crops) != len(polys):
            raise ValueError("Số ảnh cắt không khớp detector")
        if crops and not self.checked:
            original = self.original.paddlex_pipeline.text_rec_model.predict
            if read_crops(original, crops, self.batch_size) != regions["rec_texts"]:
                raise ValueError("Ảnh cắt không khớp kết quả V2")
            self.checked = True
        texts = dict(native=transcribe(regions, "baseline", self.order),
                     v2=transcribe(regions, "proposed", self.order))
        for name in ("v31", *names):
            lines = read_crops(self.get_recognizer(name).predict, crops, self.batch_size) if crops else []
            other = extract_regions(dict(rec_polys=regions["rec_polys"], rec_texts=lines))
            texts[name] = transcribe(other, "proposed", self.order)
        return texts


def score(ids, labels, predictions, names):
    rows = []
    for page in ids:
        truth = normalize(read_label(labels / (page + ".txt")))
        row = dict(page_id=page, n=len(truth))
        for name in names:
            outcome = score_page(truth, predictions[page][name])
            for key in ("s", "d", "i", "ar"):
                row[f"{name}_{key}"] = outcome[key]
        rows.append(row)
    return rows


def comparison(rows, names, split):
    report = []
    for name in names:
        ar = [r[name+"_ar"] for r in rows]
        deltas = [r[name+"_ar"] - r["v31_ar"] for r in rows]
        report.append(dict(split=split, method=name, n_pages=len(rows), ar_percent=f"{fmean(ar):.6f}",
                           delta_vs_v31_pp=f"{fmean(deltas):+.6f}",
                           delta_vs_v2_pp=f"{fmean(r[name+'_ar']-r['v2_ar'] for r in rows):+.6f}",
                           better=sum(v > 0 for v in deltas), equal=deltas.count(0),
                           worse=sum(v < 0 for v in deltas),
                           **{k: sum(r[f"{name}_{k}"] for r in rows) for k in ("s", "d", "i")}))
    return report


def select(dev):
    """Chỉ nhận điểm dev. Nếu cùng AR chọn mốc sớm hơn."""
    def mean(key):
        return fmean(row[key + "_ar"] for row in dev)

    decision = {"n_dev": len(dev), "v31_dev_ar": mean("v31")}
    for branch in BRANCHES:
        stage = max(STAGES, key=lambda s: mean(f"{branch}{s}"))
        decision[branch] = dict(stage=stage, dev_ar=mean(f"{branch}{stage}"))
    decision["delta_vs_control_pp"] = decision["B"]["dev_ar"] - decision["A"]["dev_ar"]
    decision["delta_vs_v31_pp"] = decision["B"]["dev_ar"] - decision["v31_dev_ar"]
    decision["passes_dev"] = (decision["delta_vs_control_pp"] > 0
                              and decision["delta_vs_v31_pp"] >= 0.5)
    return decision


def validate(data_root, work_dir, device):
    work = work_dir.resolve()
    manifest, exports = verify_training(work)
    mode = manifest["mode"]
    _, used, _, n_dev, n_check = SIZES[mode]
    ids = read_splits(data_root)["val"]
    dev, check = ids[:n_dev], ids[used:used+n_check]
    ids = dev + check
    paths = image_paths(data_root, ids)
    labels = data_root / "M5HisDoc_regular/label_textline"
    settings = settings_for(device, work / "v31")
    old, extended = dictionaries(work / "data")
    name = settings["ocr"]["text_recognition_model_name"]
    for key in CANDIDATES:
        folder = work / key[0] / f"export_{key[1]}"
        if recognizer_config(folder, name) != (extended if key.startswith("B") else old):
            raise ValueError(f"Từ điển xuất sai cho {key}")
    settings.update(mode=mode, exports=exports, validator_sha256=text_hash(Path(__file__)),
                    v32_dictionary_sha256=manifest["alphabet_sha256"],
                    v32_dictionary_size=len(extended))
    out = work / "validation"
    out.mkdir(exist_ok=True)
    predictions, hashes = {}, []
    engine = None

    def predict(pages, candidates):
        nonlocal engine
        signature = sha(json.dumps([settings, candidates], sort_keys=True))
        for i, p in enumerate(pages, 1):
            checksum = digest(paths[p])
            hashes.append(checksum)
            cache = work / "cache" / signature[:20] / (p + ".json")
            if cache.exists():
                record = read_json(cache)
                if (record["page"], record["input"], record["signature"]) != (p, checksum, signature):
                    raise ValueError(f"Sai nguồn cache {p}")
                texts = record["texts"]
            else:
                if engine is None:
                    engine = SharedOCR(settings, work)
                texts = engine(paths[p], candidates)
                write_json(cache, dict(page=p, input=checksum, signature=signature, texts=texts))
            if set(texts) != {*BASE, *candidates} or not all(isinstance(t, str) for t in texts.values()):
                raise ValueError(f"Thiếu kết quả cho {p}")
            predictions[p] = texts
            if i == 1 or i % 10 == 0 or i == len(pages):
                print(f"OCR {i}/{len(pages)} · {p}", flush=True)

    predict(dev, CANDIDATES)
    dev_rows = score(dev, labels, predictions, (*BASE, *CANDIDATES))
    write_csv(out / "dev_pages.csv", dev_rows)
    write_csv(out / "dev_candidates.csv", comparison(dev_rows, (*BASE, *CANDIDATES), f"dev_{n_dev}"))
    decision = select(dev_rows)
    write_json(out / "selection.json", decision)
    chosen = f"B{decision['B']['stage']}"
    print("Đã khóa theo dev", decision, flush=True)
    predict(check, (chosen,))
    check_order_only({"baseline": {p: predictions[p]["native"] for p in ids},
                      "proposed": {p: predictions[p]["v2"] for p in ids}})
    for p in ids:
        predictions[p]["v32"] = predictions[p][chosen]
    for method in FINAL:
        write_text(out / f"{method}.jsonl", "".join(json.dumps(
            dict(page_id=p, text=predictions[p][method]), ensure_ascii=False)+"\n" for p in ids))
    rows = score(ids, labels, predictions, FINAL)
    for row in rows:
        row["delta_vs_v31_pp"] = row["v32_ar"] - row["v31_ar"]
    write_csv(out / "per_page.csv", rows)
    report = (comparison(rows, FINAL, "val" if mode == "full" else "pilot")
              + comparison(rows[:n_dev], FINAL, f"dev_{n_dev}")
              + comparison(rows[n_dev:], FINAL, f"check_{n_check}"))
    write_csv(out / "comparison.csv", report)
    delta = fmean(row["delta_vs_v31_pp"] for row in rows[n_dev:])
    recommendation = "pilot" if mode == "pilot" else (
        "v32" if decision["passes_dev"] and delta > 0 else "v31")
    write_json(out / "metadata.json", dict(
        **settings, split="val", n_pages=len(ids), ids_sha256=sha(id_text(ids)),
        input_sha256=sha("".join(hashes)), selected=chosen, recommendation=recommendation,
        files_sha256={f: digest(out / f) for f in RESULTS}))
    for row in report:
        print(row["split"], row["method"], row["ar_percent"], "Δ V3.1", row["delta_vs_v31_pp"])
    print("Đề xuất", recommendation)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_data_args(cli, select_split=False)
    cli.add_argument("--work-dir", type=Path, required=True)
    cli.add_argument("--device", choices=("cpu", "gpu:0", "gpu:1"), default="gpu:0")
    validate(**vars(cli.parse_args()))
