"""Tạo lại bản nháp PDF từ lần thử 5 trang val. Dùng phông Windows có dấu Việt và Hán."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import fmean

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from prepare_data import PROJECT
from reading_order import order_indices

RUN = PROJECT / "runs" / "val_5"
RESULTS = RUN / "04_results"
INK, TEAL, MUTED, LINE = "#152F41", "#006D67", "#425F70", "#CFDDE0"
GOLD, MINT = "#9A441F", "#E7F4EF"
WIDTH, HEIGHT = A4
LEFT, RIGHT = 40, WIDTH - 40


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def number(x, signed=False):
    return format(float(x), "+.2f" if signed else ".2f").replace(".", ",")


def txt(x, y, value, size=10.5, font="Body", color=INK, align="left"):
    pdf.setFont(font, size)
    pdf.setFillColor(HexColor(color))
    draw = {"left": pdf.drawString, "right": pdf.drawRightString, "center": pdf.drawCentredString}
    draw[align](x, HEIGHT - y, str(value))


def para(y, value, x=LEFT, width=RIGHT-LEFT, size=10.6, leading=15.5):
    for line in simpleSplit(value, "Body", size, width):
        txt(x, y, line, size)
        y += leading
    return y


def rect(x, y, width, height, color):
    pdf.setFillColor(HexColor(color))
    pdf.rect(x, HEIGHT - y - height, width, height, fill=1, stroke=0)


def header(page, title, subtitle):
    rect(LEFT, 29, 21, 4, TEAL)
    txt(69, 35, "SN14    /    XỬ LÝ NGÔN NGỮ TỰ NHIÊN", 9.2, "Bold", TEAL)
    txt(RIGHT, 35, "BẢN NHÁP   •   VALIDATION", 9.2, "Bold", GOLD, "right")
    txt(LEFT, 78, title, 24, "Bold")
    txt(LEFT, 101, subtitle, 11, "Body", MUTED)
    rect(LEFT, 793, RIGHT - LEFT, 0.6, LINE)
    txt(LEFT, 811, "M5HisDoc-R    /    Giao thức B    /    PP-OCRv6 Medium", 9, "Body", MUTED)
    txt(RIGHT, 811, f"{page}   /   3", 9, "Bold", TEAL, "right")


def section(y, value):
    txt(LEFT, y, value, 14.6, "Bold", TEAL)


def first_page(rows, table, meta):
    header(1, "Nhận diện chữ Hán trên trang tài liệu cổ",
           "Thử nghiệm thứ tự đọc theo cột trên năm trang đầu của tập validation.")
    for i, (label, value, color) in enumerate([
        ("AR gốc", number(table[0]["ar_percent"]) + "%", INK),
        ("AR tách khối và sắp cột", number(table[1]["ar_percent"]) + "%", TEAL),
        ("Chênh lệch (điểm %)", number(table[1]["delta_pp"], True), TEAL)]):
        x = LEFT + 174 * i
        rect(x, 123, 167, 69, MINT if i else "#EDF2F5")
        txt(x + 12, 143, label, 10, "Bold", MUTED)
        txt(x + 12, 176, value, 22, "Bold", color)

    section(224, "Câu hỏi và phương pháp")
    para(245, "Khi mô hình đã nhận ra từng vùng, đọc sai thứ tự có thể làm sai cả trang. Nhóm thử thay đổi "
         "cách ghép các vùng chữ dọc, giữ nguyên ảnh đầu vào, bộ phát hiện, bộ nhận dạng và chữ trong mỗi vùng.")
    para(290, "Bản gốc nối các chuỗi theo thứ tự PP-OCRv6 trả về. Bản đề xuất coi một vùng là dọc khi chiều cao "
         "ít nhất bằng 1,5 lần chiều rộng. Nếu vùng dọc chiếm ít nhất 55% tổng diện tích hộp bao, hệ thống gom "
         "các đoạn theo tâm ngang, đọc cột từ phải sang trái và trong cột từ trên xuống.")
    para(345, "Trước khi gom cột, hệ thống tìm khoảng trắng để tách các khối xếp trên và dưới nhau. Dung sai "
         "gom cột bằng 0,55 lần trung vị độ rộng hộp dọc. Hệ thống chỉ dùng tọa độ dự đoán khi ghép vùng. "
         "Nhãn được mở khi tính điểm.")

    section(409, "AR theo từng trang validation")
    xs = [LEFT + 9, 215, 316, 426, RIGHT - 10]
    rect(LEFT, 423, RIGHT - LEFT, 25, INK)
    for i, label in enumerate(["Mã trang", "Số ký tự nhãn", "AR gốc (%)", "Đề xuất (%)", "Δ (điểm %)"]):
        txt(xs[i], 440, label, 9.6, "Bold", "#FFFFFF", "right" if i else "left")
    for j, row in enumerate(rows):
        y = 448 + j * 24
        if j % 2 == 0:
            rect(LEFT, y, RIGHT - LEFT, 24, "#F0F5F6")
        for i, val in enumerate([row["page_id"], row["n"], number(row["baseline_ar"]),
                                 number(row["proposed_ar"]), number(row["delta_pp"], True)]):
            color = (TEAL if float(row["delta_pp"]) >= 0 else GOLD) if i == 4 else INK
            txt(xs[i], y + 16, val, 10, "Bold" if i == 4 else "Body", color, "right" if i else "left")
    better = sum(float(r["delta_pp"]) > 0 for r in rows)
    worse = sum(float(r["delta_pp"]) < 0 for r in rows)
    txt(LEFT, 591, f"Tăng ở {better}/5 trang, giảm ở {worse}/5 trang. Nhóm đã dùng chính mẫu này để phát triển quy tắc tách khối.",
        10, "Bold", MUTED)

    section(627, "Thiết lập có thể chạy lại")
    v = meta["versions"]
    para(649, f"Python {v['python']}  •  PaddlePaddle {v['paddlepaddle']} CPU  •  PaddleOCR {v['paddleocr']}  "
         f"•  PaddleX {v['paddlex']}  •  RapidFuzz 3.14.3", size=10.3)
    para(675, "Checkpoint PP-OCRv6_medium_det và PP-OCRv6_medium_rec, không tinh chỉnh. Đầu vào là ảnh R "
         "nguyên trang. Tắt xoay trang, sửa cong và phân loại hướng dòng. Hai bản dùng chung một lần OCR.")
    para(719, "Bỏ khoảng trắng và xuống dòng, giữ nguyên mã Unicode. Căn chỉnh Levenshtein theo ký tự với N "
         "ký tự nhãn, S lần thay, D lần xóa và I lần chèn. Tính điểm từng trang rồi lấy trung bình số học.")
    rect(LEFT, 753, RIGHT - LEFT, 27, MINT)
    txt(WIDTH / 2, 771, "AR trang (%) = 100 × [1 − (S + D + I) / N]", 11.6, "Bold", TEAL, "center")
    pdf.showPage()


def draw_order(left, regions, order, accent):
    """Sơ đồ hình học dựng trực tiếp từ các polygon đầu ra, không dùng ảnh hoặc nhãn gốc."""
    polygons = regions["rec_polys"]
    scale = 239 / max(x for poly in polygons for x, _ in poly)
    rect(left - 3, 161, 246, 177, "#F4F7F8")
    for rank, index in reversed(list(enumerate(order))):
        poly = polygons[index]
        path = pdf.beginPath()
        for k, (x, y) in enumerate(poly):
            point = left + x * scale, HEIGHT - 166 - y * scale
            (path.moveTo if k == 0 else path.lineTo)(*point)
        path.close()
        pdf.setFillColor(HexColor(accent if rank < 3 else "#C9D8DC"))
        pdf.setStrokeColor(HexColor("#FFFFFF"))
        pdf.setLineWidth(0.55)
        pdf.drawPath(path, fill=1, stroke=1)
        if rank < 3:
            px = sum(x for x, _ in poly) / len(poly)
            py = sum(y for _, y in poly) / len(poly)
            txt(left + px * scale, 169 + py * scale, rank + 1, 7, "Bold", "#FFFFFF", "center")


def cached_regions(meta, page):
    settings = {k: meta[k] for k in ("ocr", "versions", "checkpoints_sha256")}
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    directory = PROJECT / "runs/ocr_cache" / key
    path, = directory.glob(f"{page}_*.json")
    return json.loads(path.read_text(encoding="utf-8"))


def second_page(row, meta):
    header(2, "Khi mô hình đọc nhảy cột", "Ví dụ trên image_1000 • Số 1, 2, 3 đánh dấu ba vùng được đọc đầu tiên.")
    regions = cached_regions(meta, "image_1000")
    order = order_indices(regions["rec_polys"], **meta["order"])
    for x, label, indices, color in [
        (43, "Thứ tự gốc", range(len(order)), GOLD),
        (312, "Đọc theo cột", order, TEAL)]:
        txt(x, 144, label, 12, "Bold", color)
        txt(x + 239, 144, f"AR {number(row['baseline_ar' if x == 43 else 'proposed_ar'])}%",
            10, "Bold", color, "right")
        draw_order(x, regions, indices, color)
    txt(LEFT, 355, "Sơ đồ 31 vùng chữ từ chính bộ phát hiện PP-OCRv6. Màu xám biểu diễn các vùng đọc sau.", 9.5,
        "Body", MUTED)
    examples = (RESULTS / "examples.jsonl").read_text(encoding="utf-8").splitlines()
    example = next(e for e in map(json.loads, examples) if e["page_id"] == "image_1000")
    for i, (name, key) in enumerate([("Dòng đầu nhãn", "ground_truth"), ("Vùng đầu bản gốc", "baseline"),
                                      ("Vùng đầu đề xuất", "proposed")]):
        y = 388 + 24 * i
        txt(LEFT + 5, y, name, 10.4, "Bold", MUTED)
        txt(196, y, example[key].splitlines()[0], 13.5, "Han", GOLD if i == 1 else TEAL)
    para(467, "Bản gốc bắt đầu ở giữa trang rồi nhảy qua các cột khác. Bản đề xuất bắt đầu từ cột ngoài cùng bên "
         "phải, trùng dòng đầu của nhãn. Dù vậy, ở dòng tiếp theo mô hình dùng U+7956 cho chữ mà nhãn ghi "
         "bằng U+FA50. Việc sắp cột không sửa được khác biệt ký tự này.")
    section(550, "Khi sắp cột vẫn chưa đủ")
    stats = next(r for r in read_csv("per_page.csv") if r["page_id"] == "image_1003")
    txt(LEFT, 573, f"image_1003    /    AR gốc {number(stats['baseline_ar'])}%    /    "
        f"AR đề xuất {number(stats['proposed_ar'])}%", 10.2, "Bold", MUTED)
    example = next(e for e in map(json.loads, examples) if e["page_id"] == "image_1003")
    rect(LEFT, 588, RIGHT - LEFT, 82, "#F0F5F6")
    for i, (name, key) in enumerate([("Dòng đầu nhãn", "ground_truth"), ("Vùng đầu bản gốc", "baseline"),
                                      ("Vùng đầu đề xuất", "proposed")]):
        y = 608 + 24 * i
        txt(LEFT + 8, y, name, 10.4, "Bold", MUTED)
        txt(196, y, example[key].splitlines()[0], 13.5, "Han", GOLD if i == 1 else TEAL)
    count = len("".join(example["proposed"].split()))
    para(696, "Bản đề xuất đưa đúng tiêu đề lên đầu nhưng ký tự thứ tư vẫn sai. Sau khi bỏ khoảng trắng, cả "
         f"hai bản chép chỉ có {count} ký tự so với {stats['n']} ký tự nhãn. Chỉ thay đổi thứ tự sẽ không bù được số chữ thiếu.")
    para(749, "Bước kiểm tra tiếp theo là đối chiếu ảnh với các vùng phát hiện, tách trường hợp bỏ sót vùng "
         "chữ khỏi trường hợp mô hình nhận dạng trả về chuỗi quá ngắn.")
    pdf.showPage()


def third_page(meta):
    header(3, "Tách khối trước khi đọc cột", "Ví dụ trên image_1002 • Hai khối chữ trên và dưới có nhiều cột trùng vị trí ngang.")
    scores = read_csv("ablation_per_page.csv")
    stats = next(r for r in scores if r["page_id"] == "image_1002")
    polys = cached_regions(meta, "image_1002")["rec_polys"]
    for poly in polys:
        xs, ys = zip(*poly)
        scale = 0.089
        rect(LEFT + (min(xs)-210)*scale, 135+(min(ys)-220)*scale,
             (max(xs)-min(xs))*scale-0.7, (max(ys)-min(ys))*scale-0.7,
             "#599798" if min(ys) < 1500 else "#7190A7")
    rect(LEFT, 246, 168, 1.5, GOLD)
    txt(LEFT, 377, "Khoảng trắng giữa hai khối", 9.6, "Bold", GOLD)
    txt(230, 151, "Một trang, hai khối dọc", 13, "Bold", TEAL)
    para(175, "Nếu sắp theo cột trên cả trang, hệ thống đọc xen kẽ phần "
         f"trên với phần dưới. AR chỉ đạt {number(stats['columns_ar'])}% dù nhiều dòng được nhận dạng đúng.", x=230, width=315)
    para(238, "Quy tắc mới tìm dải trống chạy ngang qua các hộp dự đoán. "
         "Khoảng trống phải cao ít nhất bằng trung vị bề rộng hộp dọc. Mỗi khối phải có ít nhất ba hộp dọc.",
         x=230, width=315)
    para(317, f"Đọc hết khối trên rồi mới đến khối dưới đưa AR trang này lên {number(stats['bands_ar'])}%. "
         "Với trang có tiêu đề hoặc chú thích tách rời, cần kiểm tra xem quy tắc có chia nhầm khối hay không.",
         x=230, width=315)
    section(412, "Tác động của từng bước trên 5 trang validation")
    for i, (key, label) in enumerate([("native", "Thứ tự gốc"), ("center_x", "Sắp theo tâm x"),
                                       ("columns", "Gom cột"), ("bands", "Tách khối và gom cột")]):
        value = fmean(float(r[key + "_ar"]) for r in scores)
        y = 436 + 21 * i
        txt(LEFT, y, label, 10.1, "Body")
        rect(182, y-9, 295, 9, "#E6EDF0")
        rect(182, y-9, 2.95*value, 9, TEAL if i == 3 else "#7190A7")
        txt(RIGHT-5, y, number(value)+"%", 10.1, "Bold", TEAL if i == 3 else INK, "right")
    section(536, "Bảng đối chiếu chính thức trên 1.000 trang test R")
    rect(LEFT, 550, RIGHT - LEFT, 24, INK)
    for x, name in [(49, "Phương pháp"), (254, "Nguồn"), (481, "AR (%)")]:
        txt(x, 566, name, 9.7, "Bold", "#FFFFFF")
    for i, (model, source, value) in enumerate([
        ("PP-OCRv6 Medium gốc", "Nhóm tự chạy", "Chưa chạy"),
        ("PP-OCRv6 + tách khối và sắp cột", "Nhóm tự chạy", "Chưa chạy"),
        ("Zhang et al. (2026)", "Bảng 1(a), công bố", "94,38")]):
        y = 574 + 23 * i
        if i % 2 == 0:
            rect(LEFT, y, RIGHT - LEFT, 23, "#F0F5F6")
        txt(49, y + 15, model, 10)
        txt(254, y + 15, source, 10)
        txt(RIGHT - 10, y + 15, value, 10, "Bold", MUTED, "right")
    para(667, "Sau khi đánh giá toàn bộ validation, nhóm sẽ khóa cấu hình rồi chấm hai tệp dự đoán trên test. "
         "Điều kiện xét cải tiến là AR đề xuất cao hơn AR gốc của nhóm. Chưa đủ dữ liệu để kết luận.")
    txt(LEFT, 724, "Tài liệu và dữ liệu", 10.8, "Bold", MUTED)
    links = [("M5HisDoc • HCIILAB", "https://github.com/HCIILAB/M5HisDoc"),
             ("PP-OCRv6 • PaddleOCR", "https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html"),
             ("Zhang et al. • Bảng 1(a)", "https://asciences.org/index.php/ojs/article/download/107/105#page=3")]
    for x, (name, url) in zip((40, 201, 388), links):
        txt(x, 745, name, 9.5, "Bold", TEAL)
        pdf.linkURL(url, (x, HEIGHT-750, x+144, HEIGHT-734), relative=0)
    txt(LEFT, 770, "Quy tắc chấm và mốc đối chiếu theo hướng dẫn SN14, trang 1–3. Chưa có tên thành viên và MSSV.",
        9.1, "Body", MUTED)
    pdf.showPage()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "report.pdf")
    target = parser.parse_args().output
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for name, file in [("Body", "segoeui.ttf"), ("Bold", "segoeuib.ttf"), ("Han", "simhei.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
    rows, table = read_csv("per_page.csv"), read_csv("comparison.csv")
    meta = json.loads((RUN / "03_predictions/proposed_method.meta.json").read_text(encoding="utf-8"))
    if (len(rows) != 5 or rows[0]["page_id"] != "image_1000" or meta["split"] != "val"
            or meta["order"] != dict(min_vertical_share=0.55, vertical_ratio=1.5,
                                      column_tolerance=0.55, band_gap_factor=1.0)
            or meta["ocr"]["device"] != "cpu"):
        raise ValueError("Mẫu báo cáo này dành cho cấu hình chạy thử 5 trang val ban đầu trên CPU.")
    if target.exists() and b"SN14-pilot-draft" not in target.read_bytes():
        raise FileExistsError(f"{target} đã được thay bằng bản khác. Không ghi đè.")
    pdf = Canvas(str(target), pagesize=A4)
    pdf.setTitle("SN14 | PP-OCRv6 và thứ tự đọc trên M5HisDoc-R")
    pdf.setAuthor("SN14")
    pdf.setSubject("SN14-pilot-draft")
    first_page(rows, table, meta)
    second_page(rows[0], meta)
    third_page(meta)
    pdf.save()
    print(target)
