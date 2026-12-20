# SN14 · OCR toàn trang tiếng Trung trên M5HisDoc-R

**Giao thức B - Hướng 1**. Nhóm dùng PP-OCRv6 Medium để nhận dạng từng vùng trên ảnh nguyên trang. V2 giữ nguyên mọi vùng và ký tự, chỉ đổi thứ tự đọc. Mỗi ảnh đi qua mô hình một lần cho cả hai phương pháp.

**Thành viên nhóm** 
| Họ và tên | MSSV |
|---|---:|
| Đỗ Quốc Thịnh | 23120089 |
| Đặng Nguyễn Thái Đạt | 23120227 |
| Cù Văn Nhựt | 23120153 |

## V3.1 · Tinh chỉnh bộ nhận dạng

[Notebook 05 trên Kaggle](02_code/notebooks/05_kaggle_v31.ipynb) chạy độc lập từ khâu tạo ảnh dòng đến huấn luyện, xuất mô hình và chấm validation toàn trang. V3.1 giữ từ điển gốc 18.708 ký tự, bộ phát hiện và thứ tự đọc V2. Mã này không chạy test.

Trên Kaggle, chọn GPU T4, bật Internet và gắn M5HisDoc đã giải nén. Đặt `MODE = "full"` trong ô mã đầu rồi chọn **Run All** để chạy 3 epoch và chấm 1.000 trang. Tải `SN14_v31_full.zip` trong Output. Mặc định `pilot` chỉ dùng 30 trang train và chấm 5 trang.

[Hướng dẫn, kết quả thử và cách tiếp tục khi bị ngắt](02_code/V31.md) · [Bảng thử 5 trang](04_results/v31_pilot/comparison.csv)

## Kết quả chính của V2

| Tập dữ liệu | Số trang | AR gốc | AR của V2 | Chênh lệch (điểm phần trăm) |
|---|---:|---:|---:|---:|
| [Test R](04_results/comparison.csv) | 1.000 | 8,114688% | **70,349491%** | +62,234803 |
| [Validation R](04_results/validation/comparison.csv) | 1.000 | 7,007590% | **71,364366%** | +64,356777 |

V2 cải thiện 995 trang test, giữ nguyên 3 trang và giảm điểm ở 2 trang. Mốc 94,38% trong bảng test là kết quả công bố của [Zhang và cộng sự, Bảng 1(a)](https://asciences.org/index.php/ojs/article/download/107/105#page=3). Chênh lệch trong bảng trên so sánh hai lần chấm của nhóm từ số liệu chưa làm tròn.

[Báo cáo](report.pdf) · [Điểm từng trang test](04_results/per_page.csv) · [Đóng góp từng bước trên validation](04_results/validation/ablation.csv) · [Đề bài](Guideline.pdf)

## Kiểm tra kết quả trên CPU

Chạy PowerShell ở thư mục chứa README. Dùng Python 3.11 hoặc 3.12. Có thể bỏ qua lệnh tạo môi trường nếu đã có `.venv`.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install rapidfuzz==3.14.3
& $py -X utf8 02_code/check_freeze.py --verify-run
& $py -X utf8 -m unittest discover -s 02_code/tests
```

Bước này chạy được khi chưa có M5HisDoc hay GPU. Chương trình kiểm tra mã và cấu hình đã khóa, danh sách ID, mã băm dự đoán, thông tin về mô hình, tập ký tự từng trang và AR tổng hợp từ CSV.

**Để chấm lại từ nhãn**, đặt `M5HISDOC_ROOT` tới thư mục chứa `split_train.txt`, `split_val.txt`, `split_test.txt` và `M5HisDoc_regular/label_textline/`. Thay đường dẫn ví dụ bằng đường dẫn trên máy. Khai báo lại `$py` và biến môi trường khi mở PowerShell mới.

```powershell
$env:M5HISDOC_ROOT = "D:\26-27\M5HisDoc\M5HisDoc"
& $py -X utf8 02_code/evaluate_ar.py --split test
& $py -X utf8 02_code/check_freeze.py --verify-run
```

Lệnh chấm đọc [bản gốc](03_predictions/ppocrv6_baseline.jsonl) và [bản V2](03_predictions/proposed_method.jsonl), ghi lại hai CSV trong `04_results/` và tạo `examples.jsonl` cục bộ có trích nhãn. Mỗi dòng dự đoán chứa `page_id` và `text`. Giữ tệp `.meta.json` cạnh JSONL để kiểm tra nguồn gốc.

Bộ chấm nối các dòng nhãn theo thứ tự tệp, bỏ khoảng trắng Unicode ở cả hai chuỗi và giữ nguyên dấu câu, dị thể chữ Hán. Với N ký tự nhãn, AR trang bằng `100 × (1 − (thay + xóa + chèn) / N)` theo khoảng cách Levenshtein. AR toàn tập là trung bình cộng của 1.000 trang, kể cả dự đoán rỗng và điểm âm.

## Chạy lại OCR

Để dự đoán, cần thêm ảnh JPG trong `M5HisDoc_regular/images/`. Dùng bản Regular của lớp với 2.000 trang train, 1.000 validation và 1.000 test. [Các danh sách ID](01_data/) giữ nguyên thứ tự của ba tệp split. Tập test luôn chạy đủ 1.000 trang.

### Thử 5 trang trên máy cá nhân

```powershell
& $py -m pip install -r 02_code/requirements-notebooks.txt
& $py -X utf8 02_code/prepare_data.py
& $py -X utf8 02_code/predict.py --split val --limit 5 --method both --device cpu
& $py -X utf8 02_code/evaluate_ar.py --split val --limit 5
```

`prepare_data.py` kiểm tra ảnh của cả ba tập và ghi lại danh sách ID. Lần chạy OCR đầu cần Internet để tải trọng số nếu máy chưa có. Xem đầu ra tại `runs/val_5/`. Nếu chỉ chạy dòng lệnh, có thể cài [requirements.txt](02_code/requirements.txt) thay cho gói notebook.

### Chọn notebook theo mục đích

| Notebook | Cách chạy |
|---|---|
| [01 · Baseline](02_code/notebooks/01_baseline.ipynb) | Mở trong dự án bằng kernel của `.venv`. Chạy từ trên xuống với `LIMIT = 5`, `DEVICE = "cpu"`. |
| [02 · V2](02_code/notebooks/02_proposed.ipynb) | Chạy sau 01, giữ cùng dữ liệu, thiết bị và giới hạn để dùng chung kết quả OCR. Đặt `LIMIT = None` ở cả hai nếu cần chạy đủ validation. |
| [03 · Kaggle validation](02_code/notebooks/03_kaggle_validation.ipynb) | Notebook độc lập lưu lại thí nghiệm gốc và V1. Chạy thử 30 trang, sau đó bật `RUN_FULL = True` để xuất cache 1.000 trang. Dùng bước bên dưới để tính V2. |
| [04 · Kaggle test](02_code/notebooks/04_kaggle_test.ipynb) | Notebook độc lập chứa mã V2 đã khóa. Chỉ bật `RUN_TEST = True` khi cần tái lập toàn bộ lần chạy test. Chạy từ đầu và tải `SN14_test_results.zip` từ Output. |

Trên Kaggle, dùng phiên riêng cho từng notebook 03 hoặc 04, bật Internet, chọn GPU T4 và gắn M5HisDoc đã giải nén. Cả hai dùng `gpu:0`, tự tạo môi trường Paddle riêng. Nếu có nhiều bộ dữ liệu, điền `DATA_ROOT` ở ô đầu. Giữ dữ liệu và đầu ra có nhãn ở chế độ riêng tư.

### Tái lập V2 từ kết quả validation trên CPU

Dùng `01_data/SN14_validation_results.zip` có sẵn trên máy dự án hoặc tải ZIP do notebook 03 tạo và đặt vào đường dẫn này. Git bỏ qua ZIP. Cần ảnh và nhãn validation để kiểm tra mã băm và chấm lại.

```powershell
& $py -X utf8 02_code/replay_validation.py
```

Có thể truyền `--source` với đường dẫn ZIP hoặc thư mục đã giải nén chứa `01_data/` và `runs/`. Lệnh ghi kết quả vào `runs/layout_v2/`. Bản đối chiếu nằm trong [03_predictions/validation](03_predictions/validation/) và [04_results/validation](04_results/validation/). [Báo cáo validation](04_results/validation/validation_v2.pdf) được lập trước khi chạy test.

Muốn lặp lại bước chọn tham số, chạy `& $py -X utf8 02_code/select_layout.py`. Nhóm thử 486 cấu hình tách khối trên 800 trang đầu, cố định bộ tách tốt nhất rồi thử 36 cấu hình xếp cột. 200 trang cuối dùng để kiểm tra V2. Script ghi đề xuất vào `runs/layout_v2/candidate.json` và giữ nguyên cấu hình đã khóa.

## Mã nguồn và cấu hình

- [predict.py](02_code/predict.py) dùng `PP-OCRv6_medium_det` và `PP-OCRv6_medium_rec`, không huấn luyện lại. [Cấu hình OCR](02_code/configs/ppocrv6.json) tắt xoay trang, chỉnh cong và xoay dòng.
- [reading_order.py](02_code/reading_order.py) gọi [layout_bands.py](02_code/layout_bands.py) để tách khối theo mép trên, rồi [layout_columns.py](02_code/layout_columns.py) để sắp thứ tự bằng đồ thị. [Tham số V2](02_code/configs/proposed.json) chỉ dùng tọa độ dự đoán.
- [legacy.json](02_code/configs/legacy.json) lưu tham số V1 để đối chiếu. [explore_train.py](02_code/explore_train.py) là thí nghiệm phụ dùng tần suất chữ từ tập train và 800 trang validation đầu. V2 không dùng thống kê này.
- [Bản khóa](02_code/configs/frozen.json) lưu mã băm mã nguồn, trọng số và phiên bản. Lần chạy Kaggle dùng Python 3.13.16, PaddlePaddle GPU 3.2.2, PaddleOCR 3.7.0, PaddleX 3.7.2 và RapidFuzz 3.14.3. [Metadata test](03_predictions/proposed_method.meta.json) có chi tiết môi trường và thời gian.

- Để tái tạo báo cáo trên Windows sau khi cài gói notebook, chạy `& $py -X utf8 02_code/build_report.py`.

Tham khảo [M5HisDoc](https://github.com/HCIILAB/M5HisDoc), [PP-OCRv6](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html) và [PaddleOCR 3.7.0](https://github.com/PaddlePaddle/PaddleOCR/tree/v3.7.0).
