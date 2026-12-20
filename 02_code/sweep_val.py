"""So sánh quy tắc thứ tự đọc trên validation. Không ghi đè dự đoán đã xuất."""
import argparse
from itertools import product
from statistics import fmean

from evaluate_ar import read_label, score_page, write_csv
from predict import CONFIGS, get_settings, read_json, run_ocr, transcribe
from prepare_data import add_data_args, image_paths, selection


def by_center(regions):
    def key(i):
        xs, ys = zip(*regions["rec_polys"][i])
        return -(min(xs) + max(xs)), min(ys)
    texts = regions["rec_texts"]
    return "\n".join(texts[i] for i in sorted(range(len(texts)), key=key))


def variants():
    yield "native", {}
    yield "center_x", {}
    for share, tolerance in product((0.45, 0.55, 0.70), (0, 0.35, 0.55, 0.75)):
        yield "columns", {"min_vertical_share": share, "vertical_ratio": 1.5,
                          "column_tolerance": tolerance}
    yield "bands", {**read_json(CONFIGS / "columns.json"), "band_gap_factor": 1.0}
    yield "selected", read_json(CONFIGS / "proposed.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser, select_split=False)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, help="Số trang val để kiểm tra mã")
    args = parser.parse_args()
    ids, output = selection(args.data_root, "val", args.limit)
    pages = run_ocr(image_paths(args.data_root, ids), get_settings(args.device))
    gt = {p: read_label(args.data_root / "M5HisDoc_regular/label_textline" / f"{p}.txt")
          for p in ids}
    table = []
    by_page = [{"page_id": page} for page in ids]
    for name, params in variants():
        scores = []
        for page, regions in pages.items():
            if name == "center_x":
                text = by_center(regions)
            else:
                method = "baseline" if name == "native" else "proposed"
                text = transcribe(regions, method, params)
            scores.append(score_page(gt[page], text)["ar"])
        if name == "native":
            baseline = scores
        if name != "columns" or params == read_json(CONFIGS / "columns.json"):
            for row, score in zip(by_page, scores):
                row[name + "_ar"] = score
        delta = [x - y for x, y in zip(scores, baseline)]
        table.append({
            "name": name, "min_vertical_share": params.get("min_vertical_share", ""),
            "vertical_ratio": params.get("vertical_ratio", ""),
            "column_tolerance": params.get("column_tolerance", ""),
            "band_gap_factor": params.get("band_gap_factor", ""),
            "n_val": len(ids), "ar_percent": round(fmean(scores), 6),
            "delta_pp": round(fmean(delta), 6), "better": sum(d > 0 for d in delta),
            "same": delta.count(0), "worse": sum(d < 0 for d in delta),
        })
    target = output / "04_results/order_sweep.csv"
    target.parent.mkdir(exist_ok=True, parents=True)
    write_csv(target, table)
    write_csv(target.with_name("ablation_per_page.csv"), by_page)
    print(target)
    if args.limit:
        print("Đây là lượt chạy thử. Chỉ chọn cấu hình sau khi đánh giá toàn bộ validation.")


if __name__ == "__main__":
    main()
