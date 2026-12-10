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

## Tạo repository mới và push lần đầu

Tại thư mục `final-project`, sau khi tạo một repository GitHub trống:

```bash
git init -b main
git add .
git commit -m "Initialize M5HisDoc OCR project with verified PP-OCRv6 baseline"
git remote add origin https://github.com/<OWNER>/<REPO>.git
git push -u origin main
```

Thay `<OWNER>` và `<REPO>` bằng tên thật. Sau đó mời thành viên vào repository.

## Nguồn

- [Hướng dẫn đồ án của lớp](docs/Guideline.pdf)
- [M5HisDoc](https://github.com/HCIILAB/M5HisDoc)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [Tài liệu OCR pipeline](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/OCR.html)
