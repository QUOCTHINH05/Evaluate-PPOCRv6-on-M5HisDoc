# SN14 · Nhận diện văn bản tiếng Trung trên M5HisDoc-R

**Giao thức B · OCR toàn trang · Hướng 1 cải tiến PP-OCRv6.** Nhóm dùng chung bộ phát hiện vùng chữ, thay đổi thứ tự đọc ở V2 rồi tinh chỉnh bộ nhận dạng ở V3.3 R2.

[Báo cáo](report.pdf) · [Chạy đủ 1.000 trang trên Kaggle](https://www.kaggle.com/code/thinhdo05/final-test-ppocrv6) · [Bảng kết quả](04_results/comparison.csv) · [Điểm từng trang](04_results/per_page.csv)

| Thành viên | MSSV |
|---|---:|
| Đỗ Quốc Thịnh | 23120089 |
| Đặng Nguyễn Thái Đạt | 23120227 |
| Cù Văn Nhựt | 23120153 |

## Kết quả

| Phương pháp | AR validation R (%) | AR test R (%) | Nguồn |
|---|---:|---:|---|
| PP-OCRv6 Medium gốc | 7,007590 | 8,114688 | Nhóm tự chạy |
| V2 · Sắp xếp thứ tự đọc | 71,364366 | 70,349491 | Nhóm tự chạy |
| **V3.3 R2 · Nhận dạng tinh chỉnh** | **79,661578** | **79,070633** | Nhóm tự chạy |
| Zhang et al. (2026) | — | 94,38 | [Bảng 1(a), kết quả công bố](https://asciences.org/index.php/ojs/article/download/107/105#page=3) |

Mỗi tập có 1.000 trang riêng. Trên test R, R2 tăng **70,955946 điểm phần trăm** so với bản gốc và **8,721143 điểm** so với V2. R2 cải thiện 949 trang, bằng điểm trên 17 trang và giảm trên 34 trang so với V2. Chênh lệch được tính trước khi làm tròn.

Phiên Kaggle [`sn14-08-p6v2sbfr`](04_results/summary.json) dùng một Tesla T4 (`gpu:0`). Ba hệ thống chạy chung trong 33 phút 30 giây ở bước dự đoán, từ ảnh gốc và không dùng lại bản chép lưu sẵn. [Nhật ký OCR](04_results/kaggle/logs/predict-01.log) ghi đủ 1.000 mã trang theo đúng thứ tự.

## 1. Chuẩn bị môi trường

Giải nén ZIP. Mở PowerShell trong thư mục chứa `README.md` và dùng Python 3.12. Thay đường dẫn bên dưới bằng thư mục [M5HisDoc](https://github.com/HCIILAB/M5HisDoc) của lớp chứa trực tiếp ba tệp `split_train.txt`, `split_val.txt`, `split_test.txt` và thư mục `M5HisDoc_regular`.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
$env:M5HISDOC_ROOT = "D:\datasets\M5HisDoc"
& $py -m pip install rapidfuzz==3.14.3
```

Nếu chỉ muốn kiểm tra gói nộp, chạy lệnh sau mà không cần GPU hoặc dữ liệu. Lệnh đối chiếu mã băm, ID, phiên bản, checkpoint, nhật ký và thống kê đã lưu.

```powershell
& $py -X utf8 02_code/verify_kaggle.py
```

## 2. Chạy thử hai trang trên CPU

Cần ảnh JPG trong `M5HisDoc_regular/images/` và nhãn TXT trong `M5HisDoc_regular/label_textline/`. Lần đầu cần Internet để tải hai mô hình PP-OCRv6 gốc. [Trọng số R2](02_code/models/r2/) đã có trong gói nộp.

```powershell
& $py -m pip install -r 02_code/requirements.txt
& $py -X utf8 02_code/final_predict.py --split val --limit 2 --device cpu
& $py -X utf8 02_code/final_score.py --split val --limit 2 --run-dir runs/final_val_2 --write
```

Trên hai trang validation `image_1000` và `image_1001`, nhóm đo được AR **14,7368%** cho bản gốc, **77,0451%** cho V2 và **87,4496%** cho R2. Mở `runs/final_val_2/04_results/comparison.csv` để xem điểm hoặc `runs/final_val_2/03_predictions/` để đọc bản chép. CPU có thể mất vài phút mỗi trang.

Để thử năm trang, đổi cả hai giá trị `--limit` thành `5` và đường dẫn thành `runs/final_val_5`. Chỉ validation cho phép giới hạn số trang. Các lệnh thử giữ nguyên kết quả test đã nộp.

## 3. Chấm lại 1.000 trang từ dự đoán có sẵn

Chỉ cần bước 1 và nhãn test R. [Bộ chấm](02_code/final_score.py) đọc lại từng JSONL, tính điểm từ nhãn và đối chiếu hai CSV, không chạy mạng OCR và không ghi đè kết quả. Lệnh thứ hai dùng nhãn validation để kiểm tra thêm bảng trong báo cáo.

```powershell
& $py -X utf8 02_code/final_score.py --split test
& $py -X utf8 02_code/final_score.py --split val
```

| Tệp trong [03_predictions/](03_predictions/) | Hệ thống | Cột trong bảng từng trang |
|---|---|---|
| `ppocrv6_baseline.jsonl` | PP-OCRv6 gốc, giữ thứ tự PaddleOCR | `baseline_*` |
| `proposed_method.jsonl` | V2, chỉ sắp xếp lại vùng | `proposed_*` |
| `v33_r2.jsonl` | R2, dùng thứ tự V2 và bộ nhận dạng tinh chỉnh | `r2_*` |

Mỗi dòng có `page_id` và `text`. Bộ chấm kiểm tra đủ 1.000 ID duy nhất, ghép các dòng nhãn theo thứ tự trong tệp rồi bỏ khoảng trắng và xuống dòng ở cả hai chuỗi. Giữ nguyên dấu câu và dạng chữ. Chỉ R2 loại dấu `#` ASCII ở đầu ra trước khi lưu. AR trang bằng `100 × [1 − (S + D + I) / N]`, với S, D, I là số phép thay, xóa, chèn theo Levenshtein và N là độ dài nhãn. AR toàn tập là trung bình cộng AR từng trang, kể cả trang rỗng và điểm âm.

## 4. Chạy đầy đủ trên Kaggle

Mở [Final Test PP-OCRv6 của nhóm trên Kaggle](https://www.kaggle.com/code/thinhdo05/final-test-ppocrv6) hoặc nhập [notebook 08 đi kèm](02_code/notebooks/08_kaggle_test_final.ipynb). Có thể chạy trực tiếp notebook 08.

1. Chọn GPU T4, bật Internet và gắn M5HisDoc đã giải nén như mục 1.
2. Gắn thư mục `02_code/models/r2/` với đủ ba tệp `inference.*` dưới dạng Kaggle Dataset, hoặc gắn output `SN14_v33_full.zip` của notebook 07. Nếu có nhiều nguồn dữ liệu, đặt `DATA_ROOT` và `R2_SOURCE` trong ô đầu.
3. Chọn **Save Version → Save & Run All**. Chờ thông báo đã chấm lại 1.000 trang rồi tải `SN14_test_08.zip` trong Output. Nhóm lưu [manifest gốc](04_results/kaggle/manifest.json) và [nhật ký](04_results/kaggle/logs/) tại `04_results/kaggle/`.

Để tái lập quá trình tinh chỉnh, chạy lần lượt [05](02_code/notebooks/05_kaggle_v31.ipynb) → [06](02_code/notebooks/06_kaggle_v32.ipynb) → [07](02_code/notebooks/07_kaggle_v33.ipynb) với `MODE = "full"`. Dùng output mỗi phiên cho phiên sau. Nhóm chọn R2 trên validation trước khi chạy 08. Huấn luyện sử dụng 2.000 trang train R theo [danh sách chia chính thức](01_data/).

## Cấu hình tái lập

- [PP-OCRv6 Medium](02_code/configs/ppocrv6.json) dùng `PP-OCRv6_medium_det` và `PP-OCRv6_medium_rec`, tắt xoay trang, chỉnh cong và xoay dòng. Cả ba hệ thống dùng cùng vùng phát hiện từ ảnh nguyên trang. Nhãn test chỉ dùng khi chấm.
- [V2](02_code/configs/frozen.json) tách khối và sắp xếp vùng bằng đồ thị. [R2](02_code/configs/r2.json) dùng bản xuất `R/export_2` sau 2.700 bước học tiếp từ B2, từ điển 19.170 ký tự. Các cấu hình lưu SHA-256 của từng checkpoint.
- [Môi trường test Kaggle](03_predictions/v33_r2.meta.json) dùng Python 3.13.16, PaddlePaddle GPU 3.2.2, PaddleOCR 3.7.0, PaddleX 3.7.2, RapidFuzz 3.14.3, NumPy 2.3.5, OpenCV Contrib 4.10.0.84 và Pillow 12.1.0.
- Để tạo lại báo cáo trên Windows có Segoe UI và SimHei, cài `reportlab==4.4.9` trong môi trường ở bước 1 và chạy `& $py -X utf8 02_code/build_report.py` khi đã có nhãn của cả hai tập.
