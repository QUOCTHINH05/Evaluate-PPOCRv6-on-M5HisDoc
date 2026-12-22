"""Xuất báo cáo nhóm SN14 sau khi chấm lại ba hệ thống và đối chiếu hai tập CSV."""
import argparse
import os
from pathlib import Path
from statistics import fmean

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from evaluate_ar import normalize, read_label
from final_predict import FILES
from final_score import evaluate
from predict import read_json
from prepare_data import PROJECT, add_data_args
from verify_kaggle import check_summary, verify

INK, SEA, DIM = "#152F41", "#006962", "#425C6B"
MINT, LIGHT, LINE, RED = "#E2F3EF", "#F0F4F6", "#CDDBDE", "#9B4426"
WIDTH, HEIGHT = A4
L, R = 40, WIDTH - 40
W = R - L
ZHANG = "https://asciences.org/index.php/ojs/article/download/107/105#page=3"
KAGGLE = "https://www.kaggle.com/code/thinhdo05/final-test-ppocrv6"
CASES = [
    ("image_3127", "Đúng chữ, sai vị trí",
     "Bản gốc có đúng 13 chữ mở đầu của nhãn nhưng đặt chúng ở vị trí 182 đến 194. V2 đưa cả cụm "
     "lên đầu trang. Chỉ thay cách ghép vùng đã nâng AR của trang từ 0,98% lên 94,12%."),
    ("image_2100", "Sửa được nhiều chữ",
     "Đối chiếu 13 vị trí đầu, V2 khớp 2 vị trí, R2 khớp 10. R2 đã đọc đúng ba chữ mở đầu "
     "nhưng vẫn nhầm ở vị trí 4, 8 và 12. Lợi ích ở đây đến sau bước sắp thứ tự đọc."),
    ("image_2001", "Chuyển cột quá sớm",
     "R2 sửa đúng chữ thứ tư nhưng sau chữ thứ năm, cả V2 và R2 đều nhảy tới cụm ở vị trí "
     "16 đến 20 của nhãn. Mô hình nhận dạng mới vẫn chịu ảnh hưởng của thứ tự ghép vùng V2."),
]


def num(value, digits=2, signed=False):
    return format(float(value), ("+" if signed else "") + f".{digits}f").replace(".", ",").replace("-", "−")


def count(value):
    return f"{value:,}".replace(",", ".")


def box(x, y, w, h, color):
    pdf.setFillColor(HexColor(color))
    pdf.rect(x, HEIGHT - y - h, w, h, fill=1, stroke=0)


def text(x, y, value, size=10.7, font="Body", color=INK, right=False):
    width = pdfmetrics.stringWidth(value, font, size)
    start = x - width if right else x
    if start < L - 1 or start + width > R + 1 or y > 817:
        raise ValueError(f"Tràn lề ở {y}: {value}")
    pdf.setFont(font, size)
    pdf.setFillColor(HexColor(color))
    pdf.drawString(start, HEIGHT - y, value)


def para(y, value, *, x=L, width=W, size=10.8, step=15.5, color=INK):
    for line in simpleSplit(value, "Body", size, width):
        text(x, y, line, size, color=color)
        y += step
    return y


def heading(y, value):
    text(L, y, value, 14.2, "Bold", SEA)


def link(x, y, label, url):
    text(x, y, label, 9.6, "Bold", SEA)
    w = pdfmetrics.stringWidth(label, "Bold", 9.6)
    box(x, y+3, w, 0.5, SEA)
    pdf.linkURL(url, (x, HEIGHT-y-4, x+w, HEIGHT-y+11), relative=0)


def head(page, title, subtitle):
    box(L, 29, 21, 4, SEA)
    text(L+29, 35, "SN14     /     NHẬN DIỆN VĂN BẢN TIẾNG TRUNG", 9, "Bold", SEA)
    text(R, 35, "M5HisDoc-R     •     GIAO THỨC B", 9, "Bold", DIM, True)
    text(L, 78, title, 23.5, "Bold")
    text(L, 102, subtitle, 10.8, "Body", DIM)
    box(L, 792, W, 0.6, LINE)
    text(L, 811, "PP-OCRv6 Medium     /     OCR toàn trang     /     Hướng 1", 9.4, color=DIM)
    text(R, 811, f"{page}   /   4", 9.7, "Bold", SEA, True)


def table(y, widths, labels, rows, *, highlight=-1, left=1, h=25, size=10):
    if abs(sum(widths)-W) > 1:
        raise ValueError(widths)
    for j, row in enumerate([labels, *rows]):
        chosen = j == highlight
        box(L, y, W, h, INK if not j else MINT if chosen else LIGHT if j % 2 else "#FFFFFF")
        x = L
        for i, (label, width) in enumerate(zip(row, widths, strict=True)):
            font = "Bold" if not j or chosen else "Body"
            if pdfmetrics.stringWidth(label, font, size) > width-14:
                raise ValueError(f"Ô bảng quá hẹp ({width}): {label}")
            text(x+8 if i < left else x+width-8, y+h/2+3.4, label, size, font,
                 "#FFFFFF" if not j else SEA if chosen else INK, i >= left)
            x += width
        y += h
    box(L, y, W, 0.6, LINE)
    return y


def method_page():
    head(1, "1. Bài toán và phương pháp",
         "Nhận diện chữ Hán trên tài liệu lịch sử bằng PP-OCRv6 Medium.")
    box(L, 121, W, 47, LIGHT)
    for i, (name, student) in enumerate([("Đỗ Quốc Thịnh", "23120089"),
                                        ("Đặng Nguyễn Thái Đạt", "23120227"),
                                        ("Cù Văn Nhựt", "23120153")]):
        x = L + 12 + i * 171
        text(x, 140, name, 10.7, "Bold")
        text(x, 156, student, 10, color=DIM)
    heading(199, "Từ ảnh nguyên trang đến một chuỗi văn bản")
    para(221, "Mỗi ảnh M5HisDoc-R cần một bản chép theo đúng thứ tự đọc. Một cột nhận dạng đúng "
         "nhưng đứng sai chỗ có thể làm lệch hàng trăm ký tự khi căn chỉnh. Nhóm chọn PP-OCRv6 "
         "Medium vì mô hình trả cả tọa độ và văn bản từng vùng. Nhờ đó, nhóm có thể đo riêng "
         "ảnh hưởng của cách ghép vùng trước khi thay bộ nhận dạng.")
    table(295, [120, 211, 184], ["Hệ thống", "Nhận dạng từng vùng", "Ghép bản chép"], [
        ["PP-OCRv6 gốc", "Trọng số Medium gốc", "Thứ tự PaddleOCR trả về"],
        ["V2", "Giữ nguyên từng chuỗi gốc", "Đồ thị thứ tự đọc"],
        ["V3.3 R2", "Tinh chỉnh trên dòng train R", "Đồ thị V2, lọc dấu #"],
    ], left=3, highlight=3)
    heading(426, "V2  /  Đọc theo cột dọc và theo tầng")
    para(448, "Nhóm tìm các cụm vùng có mép trên gần thẳng hàng để tách trang thành các khối "
         "từ trên xuống. Trong mỗi khối, hai mảnh gần trục cột và ít chồng lấn được nối theo "
         "hướng trên xuống dưới. Khi có nhiều mảnh đủ điều kiện, thuật toán sắp xếp tô pô chọn "
         "mảnh bên phải trước. Nhóm kiểm tra số lần xuất hiện của từng ký tự trên mỗi trang "
         "để bảo đảm V2 chỉ hoán vị các vùng.")
    heading(548, "V3.3 R2  /  Học chữ cổ và tăng số lần gặp chữ hiếm")
    para(570, "Nhóm tinh chỉnh bộ nhận dạng với từ điển gốc, sau đó bổ sung 462 ký tự có ít nhất "
         "10 lượt trong các dòng train hợp lệ. Nhóm mở rộng đầu ra CTC, bảng nhúng và phép chiếu "
         "NRTR. Nếu mô hình cũ thường đọc một chữ mới thành cùng một chữ cũ trên train, nhóm "
         "dùng lớp cũ đó để khởi tạo lớp mới. Mô hình xuất dùng bộ giải mã CTC.")
    para(646, "Trong 462 chữ mới, 385 chữ có từ 10 đến 99 lượt. Trong 43.200 lượt lấy mẫu, "
         "nhánh U lấy đều nên có 4.428 lượt chứa chữ hiếm, còn nhánh R có 10.800 lượt. "
         "Nhánh R ưu tiên chữ ít gặp theo nghịch đảo căn bậc hai tần suất và giới hạn mỗi "
         "dòng tối đa ba lượt. Nhóm gọi mốc thứ hai của mỗi nhánh là U2 và R2.")
    box(L, 716, W, 57, MINT)
    para(737, "Khi xuất bản chép, R2 bỏ riêng dấu # ASCII vì thử nghiệm validation cho thấy dấu "
         "này thường xuất hiện thừa. Bộ chấm giữ nguyên dấu # trong nhãn và trong hai bản đối chứng.",
         x=L+11, width=W-22, size=10.4, step=14.5)
    pdf.showPage()


def setup_page(run):
    head(2, "2. Thiết lập",
         "Nhóm dùng danh sách chia chính thức của M5HisDoc Regular và chỉ đánh giá ảnh nguyên trang.")
    heading(142, "Dữ liệu và cách chọn cấu hình")
    para(164, "Tập train gồm 2.000 trang với 101.370 dòng. Nhóm cắt ảnh theo đa giác train và xoay "
         "vùng dọc theo PaddleX. Sau khi bỏ dòng rỗng, dòng dài hơn 23 chữ, vượt giới hạn CTC "
         "hoặc ngoài từ điển, nhóm có 68.150 dòng với từ điển gốc và 85.944 dòng với từ điển mở rộng.")
    table(219, [137, 109, 104, 165], ["Giai đoạn", "Cỡ từ điển", "Tốc độ học", "Mốc giữ lại"], [
        ["Tinh chỉnh ban đầu", "18.708", "0,00001", "Epoch 2 trong 3 epoch"],
        ["Mở rộng từ điển", "19.170", "0,00001", "B2 sau 5.400 bước"],
        ["Tăng mẫu chữ hiếm", "19.170", "0,000005", "R2 sau 2.700 bước"],
    ], left=4, highlight=3)
    para(340, "Huấn luyện trên Kaggle T4 với Adam, batch 16, seed 14, cố định thống kê BatchNorm "
         "và tối ưu CTC cùng NRTR. Sau khi mở rộng, phần cập nhật cho lớp mới được nhân 10. "
         "Nhóm chọn epoch 2 theo AR trên 2.048 dòng dev và các mốc sau theo AR trang.")
    para(400, "Trong 1.000 trang validation, 800 trang đầu dùng chọn tham số và 200 trang cuối để "
         "kiểm tra. R2 phải hơn B2 ít nhất 0,50 điểm phần trăm, hơn nhánh U tốt nhất và giảm tối đa "
         "0,20 điểm trên nhóm có dưới 1% chữ mới. Mức tăng so với B2 phải còn dương trên 200 "
         "trang cuối. Nhóm đã chấm gốc và V2 ở giai đoạn trước, sau đó khóa R2 theo validation "
         "rồi chạy lại cả ba trên test.")
    heading(482, "Suy luận trên Kaggle")
    link(L+343, 481, "Mở notebook 08 trên Kaggle", KAGGLE)
    para(502, "PP-OCRv6_medium_det phát hiện vùng một lần trên mỗi ảnh. Ngưỡng điểm ảnh và hộp "
         "là 0,30 và 0,60, hệ số mở rộng 1,5, cạnh ngắn tối thiểu 64 px. Tắt xoay trang, chỉnh cong "
         "và xoay dòng. PP-OCRv6_medium_rec gốc và R2 nhận cùng ảnh cắt, mỗi lô 6 vùng, ngưỡng "
         "nhận dạng bằng 0. Các tệp frozen.json và r2.json lưu cấu hình và mã băm checkpoint.",
         size=10.4, step=14.5)
    v = run["versions"]
    minutes, seconds = divmod(round(run["last_attempt_seconds"]), 60)
    box(L, 560, W, 33, MINT)
    text(L+10, 581, f"1.000 trang   /   1 Tesla T4   /   {minutes} phút {seconds:02d} giây", 11, "Bold", SEA)
    text(R-10, 581, f"Phiên {run['run_id']}", 9.8, "Bold", SEA, True)
    para(608, f"Python {v['python']}, PaddlePaddle GPU {v['paddlepaddle-gpu']}, PaddleOCR {v['paddleocr']}, "
         f"PaddleX {v['paddlex']} và RapidFuzz {v['rapidfuzz']}. Thời gian trên tính cho bước dự đoán "
         "cả ba hệ thống, không dùng bản chép lưu sẵn. Sau khi xuất đủ ba JSONL, bộ chấm mới đọc "
         "nhãn test theo thứ tự dòng trong tệp.", size=10.1, step=13.3)
    heading(656, "Độ chính xác toàn trang (AR)")
    box(L, 668, W, 31, MINT)
    text(L+12, 688, "AR trang (%)  =  100 × [1 − (S + D + I) / N]", 12.3, "Bold", SEA)
    text(R-12, 688, "AR tập = trung bình 1.000 trang", 10.3, "Bold", SEA, True)
    para(718, "Kiểm tra đủ và duy nhất từng mã trang. Bỏ khoảng trắng và xuống dòng ở cả hai chuỗi, "
         "giữ thứ tự, dấu câu và dạng chữ. Căn chỉnh Levenshtein cho số phép thay S, xóa D và chèn I "
         "trên N ký tự nhãn. Giữ cả dự đoán rỗng và điểm âm.", size=10.3, step=14.5)
    link(L, 776, "M5HisDoc  /  dữ liệu", "https://github.com/HCIILAB/M5HisDoc")
    link(L+165, 776, "PP-OCRv6  /  bài báo", "https://arxiv.org/html/2606.13108v1")
    link(L+335, 776, "PaddleOCR  /  v3.7.0", "https://github.com/PaddlePaddle/PaddleOCR/tree/v3.7.0")
    pdf.showPage()



def results_page(val, test, study):
    head(3, "3. Kết quả và phân tích lỗi",
         "AR trung bình trên mỗi tập gồm 1.000 trang R. Chênh lệch tính từ điểm chưa làm tròn.")
    rows = test["per_page.csv"]
    names = ["PP-OCRv6 Medium gốc", "V2 · Thứ tự đọc", "V3.3 R2 · Đề xuất"]
    scores = [fmean(row[key + "_ar"] for row in rows) for key in FILES]
    base, v2, r2 = scores
    reference = float(test["comparison.csv"][-1]["ar_percent"])
    table(124, [158, 168, 102, 87], ["Phương pháp", "Nguồn kết quả", "Validation (%)", "Test (%)"], [
        [name, "Nhóm tự chạy trên Kaggle", num(v["ar_percent"], 4), num(s, 4)]
        for name, v, s in zip(names, val["comparison.csv"], scores, strict=True)
    ] + [["Zhang et al. (2026)", "Bảng 1(a), công bố", "—", num(reference)]],
          left=2, highlight=3, h=26, size=10.4)
    box(L, 271, W, 57, MINT)
    for i, (label, value) in enumerate([("V2 so với gốc", v2-base), ("R2 so với V2", r2-v2),
                                        ("R2 so với gốc", r2-base)]):
        x = L + 12 + i*171
        text(x, 290, label, 10.2, "Bold", SEA)
        text(x, 315, num(value, 4, True), 16.8, "Bold", SEA)
    text(R, 345, "Mức tăng AR trên test R, tính bằng điểm phần trăm.", 9.6, "Body", DIM, True)
    heading(368, "Vì sao AR của bản gốc thấp?")
    better = sum(r["v2_vs_baseline_pp"] > 0 for r in rows)
    para(390, f"Chỉ đổi thứ tự đọc đã tăng điểm ở {better} trang test dù mọi ký tự vẫn giữ nguyên. "
         "Vì vậy điểm gốc thấp chủ yếu phản ánh cách nối vùng trên trang dọc. AR toàn trang "
         "không đo riêng khả năng nhận dạng từng chữ của mô hình.")
    heading(451, "Phần cải thiện từ bộ nhận dạng và hậu xử lý")
    top = study["val_ar"]
    para(473, f"Trên validation, R2 đạt {num(top['v33_raw'], 4)}% trước khi lọc dấu # và "
         f"{num(top['v33'], 4)}% sau lọc. Cùng áp dụng bộ lọc, R2 hơn B2 0,5943 điểm. Trên 800 "
         "trang đầu, R2 hơn nhánh lấy mẫu đều U2 0,1465 điểm. Trên 200 trang cuối, R2 tăng "
         "0,6196 điểm so với B2. Nhóm dùng các trang này qua nhiều vòng phát triển.")
    para(548, "Trên các dòng dev chứa chữ mới, R2 đọc đúng 306/495 lượt chữ hiếm, so với 227/495 ở "
         "U2. So với B2, R2 tăng 0,6486 điểm trên 929 trang validation có chữ hiếm nhưng giảm "
         "0,1168 điểm trên 71 trang còn lại. Lợi ích tập trung ở các trang có chữ hiếm.")
    heading(615, "Số thao tác chỉnh sửa trên toàn bộ tập test")
    table(630, [175, 103, 118, 119], ["Phương pháp", "Thay (S)", "Bỏ sót (D)", "Chèn (I)"], [
        [name, *[count(sum(r[f"{key}_{f}"] for r in rows)) for f in "sdi"]]
        for key, name in zip(FILES, names, strict=True)
    ], highlight=3, h=23)
    fewer = sum(r["proposed_s"] - r["r2_s"] for r in rows)
    para(743, f"R2 giảm {count(fewer)} phép thay so với V2. Đây là loại lỗi giảm nhiều nhất. "
         f"R2 vượt bản gốc tự chạy theo hướng 1 và còn thấp hơn mốc công bố {num(reference-r2, 4)} "
         "điểm phần trăm.", size=10.2, step=14)
    link(L, 778, "Zhang et al. (2026)   /   Bảng 1(a)   /   Kết quả công bố trên test R", ZHANG)
    pdf.showPage()


def example(y, page, title, comment, row, texts, labels, start=0, length=13):
    values = [read_label(labels / f"{page}.txt"), *(texts[k][page] for k in FILES)]
    heading(y, f"{page}    /    {title}")
    scores = [num(row[k+"_ar"]) + "%" for k in FILES]
    text(R, y, "   →   ".join(scores), 10.4, "Bold", SEA, True)
    for i, (name, value) in enumerate(zip(["Nhãn", "PP-OCRv6 gốc", "V2", "V3.3 R2"], values)):
        top = y+12+i*25
        box(L, top, W, 24, MINT if i == 3 else LIGHT)
        text(L+10, top+16, name, 10.1, "Bold", DIM)
        fragment = normalize(value)[start:start+length]
        if not fragment:
            text(L+130, top+16, "(rỗng)", 10.5, "Body", RED)
            continue
        if any(ord(c) not in pdfmetrics.getFont("Han").face.charToGlyph for c in fragment):
            raise ValueError(f"Thiếu ký tự ở {page} / {name} / {fragment}")
        text(L+130, top+18, " ".join(fragment), 14, "Han")
    end = para(y+130, comment, size=10.3, step=14.5)
    if end > y+176:
        raise ValueError(f"Chú thích quá dài tại {page}")


def errors_page(rows, texts, labels):
    head(4, "3. Kết quả và phân tích lỗi (tiếp)",
         "Trích đầu bản chép sau chuẩn hóa. AR cả trang theo thứ tự PP-OCRv6 gốc, V2 và V3.3 R2.")
    by_id = {r["page_id"]: r for r in rows}
    for i, (page, title, comment) in enumerate(CASES):
        example(139+183*i, page, title, comment, by_id[page], texts, labels)
    heading(697, "Giới hạn của cách tiếp cận")
    gains = [r["r2_vs_v2_pp"] for r in rows]
    para(719, f"So với V2 trên test, R2 tăng ở {sum(d>0 for d in gains)} trang, bằng ở {gains.count(0)} "
         f"trang và giảm ở {sum(d<0 for d in gains)} trang. Riêng image_2828 có 80 chữ trong nhãn "
         "nhưng cả ba bản chép đều rỗng và nhận AR 0%. Sai thứ tự cũng có thể tạo ra nhiều "
         "phép thay khi căn chỉnh. Do đó, không thể quy mọi phép thay cho lỗi nhận dạng chữ.")
    pdf.showPage()


def main():
    global pdf
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser, select_split=False)
    parser.add_argument("--output", type=Path, default=PROJECT / "report.pdf")
    parser.add_argument("--fonts", type=Path, default=Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts")
    args = parser.parse_args()
    run = verify()
    val, _ = evaluate(args.data_root, PROJECT, "val")
    test, texts = evaluate(args.data_root, PROJECT, "test")
    study = read_json(PROJECT / "04_results/validation/r2_analysis.json")
    check_summary(run, test["per_page.csv"], texts)
    for name, file in [("Body", "segoeui.ttf"), ("Bold", "segoeuib.ttf"), ("Han", "simhei.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(args.fonts / file)))
    pdf = Canvas(str(args.output), pagesize=A4, invariant=1)
    pdf.setTitle("SN14 | Nhận diện văn bản tiếng Trung trên M5HisDoc-R")
    pdf.setAuthor("Đỗ Quốc Thịnh, Đặng Nguyễn Thái Đạt, Cù Văn Nhựt")
    pdf.setSubject("Giao thức B | So sánh PP-OCRv6 Medium gốc, V2 và V3.3 R2")
    method_page()
    setup_page(run)
    results_page(val, test, study)
    errors_page(test["per_page.csv"], texts, args.data_root / "M5HisDoc_regular/label_textline")
    pdf.save()


if __name__ == "__main__":
    main()
