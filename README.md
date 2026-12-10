# Evaluate Chinese OCR on M5HisDoc

Repository cho đồ án nhận dạng văn bản lịch sử tiếng Trung trên **M5HisDoc**, dùng **giao thức B: OCR toàn trang**.
Hướng hiện tại: chạy PP-OCRv6 medium gốc, xác minh phép chấm và cải tiến thứ tự đọc/bố cục trên validation.

## Trạng thái hiện tại

| Hạng mục | Trạng thái / kết quả |
|---|---|
| Baseline | `PP-OCRv6_medium_det` + `PP-OCRv6_medium_rec`, engine `paddle_static` |
| Test chính thức | 1.000 trang M5HisDoc-R |
| AR macro test | **13,945796895930343%** |
| Audit độc lập | Toàn bộ 1.000 trang khớp; không có page mismatch |
| Trang AR âm | 24/1.000 |
| Lỗi runtime / dự đoán rỗng | 0 / 0 |
| Bước tiếp theo | Baseline validation đầy đủ; P1: thứ tự đọc theo vùng/cột |

Đây là AR OCR **toàn trang**, chịu tác động của phát hiện, nhận dạng, phạm vi text và thứ tự đọc.
Kết quả và cấu hình đã xác minh nằm trong [results/baseline_test_R](results/baseline_test_R/).
Chi tiết: [giao thức](docs/PROTOCOL.md), [dữ liệu](data/README.md), [tái lập](docs/REPRODUCIBILITY.md), [kế hoạch](docs/ROADMAP.md).

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `notebooks/01_ppocrv6_baseline_kaggle.ipynb` | Notebook baseline đã sửa parser, xóa outputs, mặc định smoke |
| `src/evaluate_ar.py` | Helper và CLI chấm AR, trích từ notebook |
| `scripts/audit_ppocrv6_run.py` | Kiểm tra độc lập output cũ, không cần GPU |
| `configs/` | Cấu hình baseline thực tế và mẫu đường dẫn |
| `data/splits/` | Danh sách train/val/test chính thức, chỉ chứa ID |
| `results/` | Số liệu nhỏ đã xác minh để nhóm cùng xem |
| `docs/` | Hướng dẫn đồ án, giao thức, tái lập và kế hoạch |
| `outputs/` | Output lớn của mỗi máy, được Git bỏ qua |

## Bắt đầu

```bash
git clone https://github.com/<OWNER>/<REPO>.git
cd <REPO>
python -m venv .venv
```

Kích hoạt môi trường: Windows PowerShell dùng `.venv\Scripts\Activate.ps1`; Linux/macOS dùng `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
```

Các lệnh trên chỉ cài phụ thuộc chấm điểm. **Suy luận GPU được cài trong notebook Kaggle**, có khóa phiên bản Paddle/PaddleOCR/PaddleX và kiểm tra GPU.
Audit độc lập chỉ dùng thư viện chuẩn Python; có thể chạy mà không cài Paddle.

### Chạy baseline trên Kaggle

1. Import notebook trong `notebooks/`, thêm dataset và chọn GPU.
2. Điền `DATA_ROOT_HINT` nếu notebook không tự tìm đúng dữ liệu. Dataset root có ba file split và `M5HisDoc_regular/`.
3. Chạy mặc định `MODE="smoke"` trên 10 trang validation để kiểm tra môi trường.
4. Chạy `MODE="validation"` để phân tích/chọn cải tiến. Khi phương pháp đã khóa, dùng `MODE="test"` cho đánh giá cuối.
5. Save Version kèm outputs và giữ ZIP run. Chỉ file `.ipynb` có ảnh/bảng hiển thị không thay thế predictions JSONL của đủ 1.000 trang.

### Audit kết quả đã lưu

```bash
python scripts/audit_ppocrv6_run.py --run-dir outputs/test_R_1000_a16494187344 --data-root /path/to/M5HisDoc --out outputs/audit_test_R
```

Thay hai đường dẫn theo máy. Script yêu cầu đủ đúng 1.000 ID của split trong run, kiểm tra GT/prediction/AR và ghi `audit_summary.json`, `audit_pages.csv`.
`all_scoring_checks_passed=true` nghĩa phép chấm khớp, không có nghĩa mô hình đã nhận dạng tốt.

## Dữ liệu và cộng tác

Ảnh, nhãn văn bản, checkpoint và output lớn được lưu ngoài Git. Chỉ commit split IDs, mã, cấu hình và bảng kết quả nhỏ.
Mỗi thành viên tự đặt đường dẫn theo [data/README.md](data/README.md).
Quy trình branch/PR và mẫu thí nghiệm nằm trong [CONTRIBUTING.md](CONTRIBUTING.md).

## Kế hoạch làm việc

### Đã có

- Notebook baseline PP-OCRv6 medium chạy được trên Kaggle.
- Sửa và kiểm tra parser polygon GT; thống nhất chuẩn hóa và AR macro.
- Baseline test R: 13,9458%, đủ 1.000 trang, audit độc lập khớp toàn bộ.
- Chẩn đoán smoke 10 validation: giữ nguyên prediction và chỉ sắp xếp hình học đưa AR từ 18,4688% lên 44,1365%.
  Đây là phép thử chẩn đoán, chưa phải phương pháp cuối. Một số trang nhiều khối còn giảm điểm.

### Công việc tiếp theo

| Mã | Công việc | Đầu ra | Trạng thái |
|---|---|---|---|
| V0 | Chạy baseline đủ 1.000 validation | JSONL, per-page, summary, config | Cần thực hiện |
| P1 | Thứ tự đọc theo vùng/cột, hỗ trợ ngang/dọc | Module và so sánh paired trên validation | Chưa triển khai |
| P2 | Phân tích bỏ sót/gộp dòng, crop, orientation/unwarping | Ví dụ + ablation validation | Chưa triển khai |
| B3 | Kết hợp P1/P2 có bằng chứng tốt | Cấu hình khóa và validation đầy đủ | Chờ P1/P2 |
| T1 | Chạy phương pháp cuối trên đúng test R | Bảng baseline/proposed, delta AR | Chờ khóa phương pháp |
| R1 | Viết báo cáo và minh họa lỗi | Báo cáo theo Guideline | Song song với thí nghiệm |

Ưu tiên P1 trước fine-tune vì smoke đã cho bằng chứng về lỗi thứ tự đọc.
Không dùng GT để chọn thứ tự tốt nhất cho từng trang khi báo giao thức B.

### Điểm cần kiểm chứng

- Sắp xếp toàn trang theo x không đủ cho vùng phụ, hai trang đối diện, chú thích, bảng và cột kép.
- Text thật ngoài phạm vi nhãn có thể tạo insertion; không tự dùng GT để lọc text đó.
- 24 trang test âm không giải thích toàn bộ AR thấp: median test khoảng 10,33%.
- Chưa có ablation để kết luận UVDoc/orientation là nguyên nhân chính.
- Giữ test baseline cố định; chọn thay đổi trên validation, ghi rõ test đã được xem để audit.


Thay `<OWNER>` và `<REPO>` bằng tên thật. Sau đó mời thành viên vào repository.

## Nguồn

- [Hướng dẫn đồ án của lớp](docs/Guideline.pdf)
- [M5HisDoc](https://github.com/HCIILAB/M5HisDoc)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [Tài liệu OCR pipeline](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/OCR.html)
