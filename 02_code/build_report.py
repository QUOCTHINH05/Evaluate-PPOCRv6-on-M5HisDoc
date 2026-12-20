"""Tạo báo cáo kết quả đã chốt từ CSV, dự đoán và hai trích đoạn nhãn test."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from check_freeze import LOCK, text_hash, verify_code, verify_run
from evaluate_ar import normalize, read_label, read_predictions
from prepare_data import PREDICTIONS, PROJECT, add_data_args

RESULTS = PROJECT / "04_results"
BLUE = "#315D85"
INK, TEAL, MUTED, LINE = "#152F41", "#006D67", "#425F70", "#CFDDE0"
GOLD, MINT = "#9A441F", "#E7F4EF"
WIDTH, HEIGHT = A4
LEFT, RIGHT = 40, WIDTH - 40
W = RIGHT - LEFT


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


def section(y, value):
    txt(LEFT, y, value, 14.6, "Bold", TEAL)


def head(page, title, subtitle):
    rect(LEFT, 28, 21, 4, TEAL)
    txt(69, 35, "SN14    /    OCR TOÀN TRANG    /    M5HisDoc-R", 9.2, "Bold", TEAL)
    txt(RIGHT, 35, "PP-OCRv6    •    GIAO THỨC B", 9.2, "Bold", BLUE, "right")
    txt(LEFT, 76, title, 23, "Bold")
    txt(LEFT, 100, subtitle, 10.8, "Body", MUTED)
    rect(LEFT, 793, W, 0.6, LINE)
    txt(LEFT, 811, "PP-OCRv6 Medium    /    Cấu hình V2    /    " + text_hash(LOCK)[:16], 9, "Body", MUTED)
    txt(RIGHT, 811, f"{page}   /   3", 9, "Bold", TEAL, "right")


def table(y, labels, rows, xs, highlight=-1):
    for j, values in enumerate([labels] + rows):
        color = INK if j == 0 else (MINT if j == highlight else "#F1F5F7" if j % 2 else "#FFFFFF")
        rect(LEFT, y+24*j, W, 24, color)
        for i, (label, x) in enumerate(zip(values, xs)):
            txt(x, y+24*j+16, label, 10, "Bold" if j in (0, highlight) else "Body",
                "#FFFFFF" if j == 0 else TEAL if j == highlight else INK, "left" if i == 0 else "right")


def test_page(rows, scores, meta):
    head(1, "Nhận diện chữ Hán trên tài liệu cổ",
         "Giao thức B dùng ảnh nguyên trang. Nhóm đánh giá trên 1.000 trang test của M5HisDoc Regular.")
    base, v2, reference = scores
    metrics = [("AR gốc", number(base["ar_percent"]) + "%"),
               ("AR sau khi xếp lại", number(v2["ar_percent"]) + "%"),
               ("Mức tăng (điểm %)", number(v2["delta_pp"], True))]
    for i, (label, value) in enumerate(metrics):
        x = LEFT + i * 174
        rect(x, 122, 167, 68, MINT if i else "#EDF2F5")
        txt(x+12, 143, label, 10.3, "Bold", MUTED)
        txt(x+12, 175, value, 22, "Bold", TEAL if i else INK)
    section(225, "Thứ tự đọc ảnh hưởng đến điểm toàn trang ra sao?")
    para(248, "Nhóm chọn PP-OCRv6 Medium vì mô hình trả về cả văn bản và tọa độ từng vùng. Với tài liệu "
         "viết dọc, một đoạn đúng chữ vẫn có thể nằm sai vị trí trong bản chép. Nhóm giữ nguyên từng vùng "
         "và chuỗi ký tự để đo riêng tác động của cách ghép chúng thành trang.")
    para(307, "Bản gốc nối các chuỗi theo thứ tự mô hình trả về. V2 chia trang thành các khối, đọc các cột "
         "từ phải sang trái và nối các mảnh cùng cột từ trên xuống. Cả hai dùng chung một lượt "
         "OCR mỗi ảnh. Nhóm không huấn luyện lại và chỉ dùng nhãn để chấm điểm.")
    section(378, "Kết quả test trên bộ R")
    table(393, ["Phương pháp", "Nguồn kết quả", "AR trên R (%)"],
          [[name, row["source"], number(row["ar_percent"])] for name, row in
           [("PP-OCRv6 Medium gốc", base), ("PP-OCRv6 Medium + V2", v2),
            (reference["method"], reference)]], [LEFT+10, 421, RIGHT-10], highlight=2)
    deltas = [float(r["delta_pp"]) for r in rows]
    gap = float(reference["ar_percent"]) - float(v2["ar_percent"])
    para(512, f"So với bản gốc, V2 tăng điểm ở {sum(x > 0 for x in deltas)} trang, giữ nguyên ở "
         f"{deltas.count(0)} trang và giảm ở {sum(x < 0 for x in deltas)} trang. Kết quả của nhóm thấp hơn "
         f"mốc công bố của Zhang và cộng sự {number(gap)} điểm phần trăm. Mức tăng ở trên được tính "
         "từ hai kết quả của nhóm trước khi làm tròn.")
    section(579, "Thiết lập và cách chấm")
    seconds = meta["ocr_seconds_excluding_init"]
    para(602, "Kaggle GPU 0 chạy PP-OCRv6_medium_det và PP-OCRv6_medium_rec với PaddleOCR 3.7.0, "
         "PaddleX 3.7.2 và PaddlePaddle GPU 3.2.2. Nhóm tắt xoay trang, chỉnh cong và xoay dòng. "
         f"Thời gian OCR trung bình là {number(seconds/len(rows))} giây mỗi trang, chưa tính khởi tạo.")
    para(661, "Bộ chấm nối các dòng nhãn theo thứ tự trong tệp rồi bỏ khoảng trắng Unicode ở cả hai chuỗi. "
         "Dấu câu và biến thể chữ Hán được giữ nguyên. Với N ký tự nhãn, RapidFuzz 3.14.3 tính khoảng cách "
         "Levenshtein. Điểm cuối là trung bình cộng của AR từng trang, giữ cả điểm âm.")
    rect(LEFT, 727, W, 42, MINT)
    txt(WIDTH/2, 753, "AR trang (%) = 100 × [1 − (số lần thay + xóa + chèn) / N]", 11.4,
        "Bold", TEAL, "center")
    pdf.showPage()


def validation_page():
    head(2, "Cách xác định thứ tự đọc",
         "Nhóm dùng lại các vùng OCR đã lưu trên Kaggle để so sánh bảy cách ghép văn bản trên validation.")
    series = [("native", "Thứ tự gốc"), ("center_x", "Sắp theo tâm ngang"),
              ("columns_v1", "Gom cột V1"), ("bands_v1", "Khe trắng + gom cột V1"),
              ("graph_only", "Chỉ dùng đồ thị"), ("aligned_only", "Mép trên + gom cột V1"),
              ("v2", "Mép trên + đồ thị V2")]
    data = {r["method"]: r for r in read_csv("validation/ablation.csv")}
    fields = ["dev_800", "check_200", "val_1000"]
    table(124, ["Phương pháp", "800 trang (%)", "200 trang (%)", "Cả tập (%)"],
          [[name] + [number(data[key][k]) for k in fields] for key, name in series],
          [LEFT+10, 311, 431, RIGHT-10], highlight=7)
    gain = float(data["v2"]["val_1000"]) - float(data["bands_v1"]["val_1000"])
    para(341, "Trên 800 trang đầu, nhóm thử 486 cấu hình tách khối, giữ cấu hình tốt nhất rồi thử 36 cách "
         "xếp cột. Nhóm dùng 200 trang cuối để kiểm tra V2 và chốt tham số trước khi chạy test. "
         f"Trên cả 1.000 trang validation, V2 tăng {number(gain)} điểm phần trăm so với V1.")
    section(412, "1    Tìm điểm bắt đầu của từng khối văn bản")
    para(436, "V1 tìm một khe trắng ngang trang. Một cột kéo dài qua khe có thể khiến V1 bỏ qua ranh giới. "
         "V2 tìm các vùng có mép trên gần thẳng hàng. Nhóm lấy trung vị độ rộng của các hộp dọc làm "
         "đơn vị w để quy tắc thích ứng với cỡ chữ.")
    para(493, "Một cụm cần ít nhất ba mép trên trong khoảng w, trải trên ít nhất 30% chiều rộng vùng chữ. "
         "Mỗi vùng cắt qua ranh giới làm giảm hai điểm hỗ trợ. Khoảng cách giữa hai đầu khối phải lớn hơn "
         "4w. Khi không đủ bằng chứng, V2 giữ cả trang trong một khối.")
    section(564, "2    Xác định mảnh chữ nào phải đọc trước")
    para(588, "Với hai vùng lân cận, V2 nối vùng trên tới vùng dưới nếu hai tâm ngang cách nhau dưới 0,55 "
         "lần độ rộng trung bình và phần chồng dọc dưới 45% chiều cao vùng ngắn hơn. Các cạnh luôn đi từ "
         "trên xuống nên đồ thị không có chu trình.")
    para(645, "Khi sắp xếp tô pô, V2 chọn vùng ngoài cùng bên phải trong số các vùng đã đủ điều kiện đọc. "
         "Cách này cho phép một tiêu đề rộng đứng trước nhiều dòng chú giải hẹp trong cùng khối.")
    rect(LEFT, 700, W, 70, MINT)
    txt(LEFT+12, 720, "Đóng góp của hai bước trên 1.000 trang validation", 10.5, "Bold", TEAL)
    para(740, "Chỉ thay quy tắc tách khối đã đưa AR từ 57,24% lên 67,47%. Thay tiếp cách xếp cột "
         "bằng đồ thị đưa AR lên 71,36%. Có thể đối chiếu từng bước trong ablation.csv.",
         x=LEFT+12, width=W-24, size=10.2)
    pdf.showPage()


def examples_page(rows, labels, predictions):
    head(3, "Khi nào xếp lại cột vẫn sai?",
         "Hai ví dụ lấy từ tập test. Mỗi dòng trích 12 ký tự đầu sau khi bỏ khoảng trắng, điểm tính trên cả trang.")
    by_id = {r["page_id"]: r for r in rows}
    for page, y, heading, explanation in [
        ("image_3127", 137, "Đọc đúng điểm bắt đầu",
         "Năm chữ mở đầu của bản gốc nằm ở vị trí 188–192 trong nhãn dài 204 chữ. V2 đưa phần đầu "
         "về đúng vị trí. Trên cả trang còn 12 phép thay ký tự, không có phép chèn hay xóa."),
        ("image_2001", 358, "Chuyển dòng quá sớm",
         "Ở ký tự thứ tư, V2 dùng một biến thể khác của chữ trong nhãn. Sau ký tự thứ năm, V2 nhảy "
         "sang đầu dòng nhãn thứ hai. Chuỗi tiếp tục lệch dù ba chữ mở đầu đã đúng.")]:
        r = by_id[page]
        section(y, f"{page}    /    {heading}")
        txt(RIGHT, y, f'{number(r["baseline_ar"])}%   →   {number(r["proposed_ar"])}%',
            11, "Bold", TEAL if float(r["delta_pp"]) > 0 else GOLD, "right")
        values = [read_label(labels / (page+".txt")), predictions["baseline"][page],
                  predictions["proposed"][page]]
        for i, (name, text) in enumerate(zip(["Nhãn", "PP-OCRv6 gốc", "V2"], values)):
            top = y+15+32*i
            rect(LEFT, top, W, 31, MINT if i == 2 else "#EFF4F6")
            txt(LEFT+12, top+20, name, 10.4, "Bold", MUTED)
            txt(LEFT+156, top+22, " ".join(normalize(text)[:12]), 16, "Han")
        para(y+131, explanation)
    section(558, "Các lỗi còn lại trên tập test")
    totals = []
    for key, name in [("baseline", "PP-OCRv6 gốc"), ("proposed", "V2")]:
        edits = [format(sum(int(r[key+"_"+k]) for r in rows), ",").replace(",", ".") for k in "sdi"]
        totals.append([name, *edits, number(median(float(r[key+"_ar"]) for r in rows))])
    table(574, ["Phương pháp", "Thay", "Xóa", "Chèn", "AR trung vị (%)"], totals,
          [LEFT+10, 239, 323, 409, RIGHT-10], highlight=2)
    para(666, "Các số đếm trên là phép sửa sau khi căn chỉnh toàn trang. Khi thứ tự thay đổi, số phép sửa "
         "cũng thay đổi dù chữ nhận dạng giữ nguyên. Trên image_2828, cả hai bản đều trả chuỗi rỗng "
         "cho 80 ký tự nhãn, nên trang này vẫn được tính với AR bằng 0%.")
    para(722, "Xếp lại vùng giúp giải quyết lỗi thứ tự. Để khôi phục phần chữ bị bỏ sót hoặc nhận sai, "
         "nhóm cần đánh giá riêng bộ phát hiện và bộ nhận dạng trên dữ liệu phát triển.")
    txt(LEFT, 777, "Đối chiếu   /   03_predictions/*.jsonl    •    04_results/per_page.csv    •    Zhang et al. (2026), Bảng 1(a)",
        9, "Body", MUTED)
    pdf.showPage()


def main():
    global pdf
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser, select_split=False)
    parser.add_argument("--output", type=Path, default=PROJECT / "report.pdf")
    parser.add_argument("--fonts", type=Path, default=Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts")
    args = parser.parse_args()
    verify_run(verify_code())
    for name, file in [("Body", "segoeui.ttf"), ("Bold", "segoeuib.ttf"), ("Han", "simhei.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(args.fonts / file)))
    rows = read_csv("per_page.csv")
    ids = [r["page_id"] for r in rows]
    folder = PROJECT / "03_predictions"
    predictions = {key: read_predictions(folder / file, ids) for key, file in PREDICTIONS.items()}
    meta = json.loads((folder / "proposed_method.meta.json").read_text(encoding="utf-8"))
    pdf = Canvas(str(args.output), pagesize=A4, invariant=1)
    pdf.setTitle("SN14 | Nhận diện chữ Hán trên M5HisDoc-R")
    pdf.setAuthor("SN14")
    test_page(rows, read_csv("comparison.csv"), meta)
    validation_page()
    examples_page(rows, args.data_root / "M5HisDoc_regular/label_textline", predictions)
    pdf.save()


if __name__ == "__main__":
    main()
