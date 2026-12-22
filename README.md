# SN14 · Nhận diện văn bản tiếng Trung trên M5HisDoc-R

**Giao thức B · Hướng 1.** Nhóm so sánh PP-OCRv6 Medium gốc với V2 (đổi thứ tự đọc) và V3.3 R2 (giữ thứ tự V2, tinh chỉnh nhận dạng và lọc dấu `#`). Cả ba nhận ảnh nguyên trang và tự phát hiện vùng chữ.

[Báo cáo](report.pdf) · [Đề bài](Guideline.pdf) · [Điểm test](04_results/comparison.csv) · [Từng trang test](04_results/per_page.csv) · [Validation](04_results/validation/comparison.csv) · [Cách chọn R2](02_code/V33.md)

| Thành viên | MSSV |
|---|---:|
| Đỗ Quốc Thịnh | 23120089 |
| Đặng Nguyễn Thái Đạt | 23120227 |
| Cù Văn Nhựt | 23120153 |

## Kết quả

| Hệ thống | AR validation R (%) | AR test R (%) | Nguồn |
|---|---:|---:|---|
| PP-OCRv6 Medium gốc | 7,007590 | 8,114688 | Nhóm tự chạy |
| V2 | 71,364366 | 70,349491 | Nhóm tự chạy |
| **V3.3 R2** | **79,661578** | **79,070633** | Nhóm tự chạy |
| Zhang et al. (2026) | — | 94,38 | [Bảng 1(a), công bố](https://asciences.org/index.php/ojs/article/download/107/105#page=3) |

Mỗi cột dùng 1.000 trang riêng. Trên test, R2 tăng **70,955946 điểm phần trăm** so với bản gốc và **8,721143 điểm** so với V2. So với V2, R2 tăng ở 949 trang, bằng ở 17 trang và giảm ở 34 trang. Các mức chênh lệch tính trước khi làm tròn.

Nhóm đã chạy gốc và V2 trên Kaggle ở giai đoạn trước. Sau khi chốt R2 trên validation, nhóm chạy lại cả ba trên GTX 1650 Ti với cùng vùng dự đoán. Hai JSONL gốc và V2 trùng từng byte với bản Kaggle. Nhóm giữ metadata Kaggle của hai tệp và ghi SHA-256 của cả ba tệp chạy lại trong metadata R2. Nhóm giữ nguyên cấu hình R2 sau test.

## Chấm lại bằng CPU

Chạy PowerShell tại thư mục dự án với Python 3.12. Đặt `M5HISDOC_ROOT` tới thư mục chứa ba tệp `split_train.txt`, `split_val.txt`, `split_test.txt` và thư mục `M5HisDoc_regular/label_textline/`. Tải bộ dữ liệu theo [hướng dẫn của lớp](Guideline.pdf).

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
$env:M5HISDOC_ROOT = "D:\26-27\M5HisDoc\M5HisDoc"
& $py -m pip install rapidfuzz==3.14.3
& $py -X utf8 02_code/final_score.py --split test
& $py -X utf8 02_code/final_score.py --split val
```

[final_score.py](02_code/final_score.py) kiểm tra split, ID, cấu hình và SHA-256, chấm lại từng trang rồi đối chiếu hai CSV của tập tương ứng. Hai lệnh trên chỉ đọc kết quả. Mỗi dòng JSONL có `page_id` và `text`, kể cả trang rỗng. [03_predictions/](03_predictions/) lưu test, [03_predictions/validation/](03_predictions/validation/) lưu validation.

- `ppocrv6_baseline.jsonl` là bản gốc, giữ thứ tự PaddleOCR.
- `proposed_method.jsonl` là V2, giữ tên tệp và khóa `proposed` từ notebook 04.
- `v33_r2.jsonl` là bản cuối. Chỉ R2 bỏ dấu `#` ASCII ở đầu ra trước khi lưu. Nhãn giữ nguyên.
- [evaluate_ar.py](02_code/evaluate_ar.py) cung cấp phép căn chỉnh dùng chung. Nhóm nối nhãn theo thứ tự trong tệp, bỏ khoảng trắng Unicode và xuống dòng, giữ nguyên dấu câu và dị thể. AR trang bằng `100 × (1 − (S + D + I) / N)`. S, D, I lần lượt là số phép thay, xóa, chèn theo Levenshtein, N là độ dài nhãn. Lấy trung bình cộng AR từng trang, kể cả điểm âm. `delta_pp` trong bảng tổng hợp tính so với gốc.

## Chạy lại OCR

Cần thêm `M5HisDoc_regular/images/*.jpg`. Lệnh dưới cài bản CPU, tải hai checkpoint gốc khi chạy lần đầu và thử trên hai trang validation. [Mô hình suy luận R2](02_code/models/r2/) đã đi kèm dự án. Không cần tải các gói huấn luyện.

```powershell
& $py -m pip install -r 02_code/requirements.txt
& $py -X utf8 02_code/final_predict.py --split val --limit 2 --device cpu
& $py -X utf8 02_code/final_score.py --split val --limit 2 --run-dir runs/final_val_2 --write
```

Để tái lập test, dùng môi trường GPU riêng với `paddlepaddle-gpu==3.2.2` thay cho `paddlepaddle` trong [requirements.txt](02_code/requirements.txt), hoặc đổi thiết bị thành `cpu`. Test yêu cầu đủ 1.000 trang. Khi bị ngắt, chạy lại cùng lệnh để tận dụng các trang đã lưu theo mã băm ảnh và cấu hình.

```powershell
& $py -X utf8 02_code/final_predict.py --split test --device gpu:0
& $py -X utf8 02_code/final_score.py --split test --run-dir runs/final_test_all --write
```

Lệnh mới ghi vào `runs/`. Dùng đúng cặp `final_predict.py` và `final_score.py` khi chạy cả ba hệ thống. Các lệnh trực tiếp `predict.py` và `evaluate_ar.py` dành cho cặp gốc/V2 và có thể ghi đè tệp chính nếu truyền `--split test`.

### Thiết lập đã dùng

- [01_data/](01_data/) giữ thứ tự chia chính thức với 2.000 trang train, 1.000 validation và 1.000 test. Nhãn test chỉ dùng để chấm sau khi có đủ dự đoán.
- [Cấu hình gốc](02_code/configs/ppocrv6.json) dùng `PP-OCRv6_medium_det` và `PP-OCRv6_medium_rec`, tắt xoay trang, chỉnh cong và xoay dòng. [V2](02_code/configs/frozen.json) tách khối rồi sắp các mảnh cột theo đồ thị. [R2](02_code/configs/r2.json) thay bộ nhận dạng bằng `R/export_2` từ notebook 07, dùng từ điển 19.170 ký tự. Các vùng do detector dự đoán được chia sẻ giữa ba hệ thống.
- PaddleOCR 3.7.0, PaddleX 3.7.2, PaddlePaddle GPU 3.2.2, OpenCV Contrib 4.10.0.84 và RapidFuzz 3.14.3. [Validation](03_predictions/validation/v33_r2.meta.json) dùng Kaggle T4 và Python 3.13.16. [Test](03_predictions/v33_r2.meta.json) dùng Python 3.12.3. Tệp metadata lưu phiên bản thực và SHA-256 của trọng số, ảnh và bản chép. Khác thiết bị hoặc thư viện có thể làm thay đổi một số dự đoán.

## Notebook và huấn luyện

Để tái lập quá trình tinh chỉnh trên Kaggle, chạy **05 → 06 → 07** trong các phiên riêng tư với GPU T4, Internet, M5HisDoc đã giải nén và `MODE = "full"`. Các notebook này tự chứa mã và không chấm test. Lưu đầu ra của mỗi phiên làm đầu vào cho phiên sau.

| Notebook | Mục đích và đầu vào |
|---|---|
| [01](02_code/notebooks/01_baseline.ipynb) → [02](02_code/notebooks/02_proposed.ipynb) | Chạy thử gốc rồi V2 bằng kernel cục bộ, cùng tập và thiết bị. |
| [03](02_code/notebooks/03_kaggle_validation.ipynb) | Thu dự đoán vùng trên validation. Dùng `replay_validation.py --source <zip>` và `select_layout.py` để xem lại cách chọn V2. |
| [04](02_code/notebooks/04_kaggle_test.ipynb) | Tái lập riêng cặp gốc và V2 đã khóa trên Kaggle. |
| [05](02_code/notebooks/05_kaggle_v31.ipynb) | [Tinh chỉnh nhận dạng](02_code/V31.md) từ trọng số gốc. Giữ epoch 2. |
| [06](02_code/notebooks/06_kaggle_v32.ipynb) | [Mở rộng từ điển](02_code/V32.md) từ checkpoint epoch 2 của 05. Giữ B2. |
| [07](02_code/notebooks/07_kaggle_v33.ipynb) | [Lấy mẫu chữ hiếm](02_code/V33.md) từ `SN14_v32_full.zip` của 06. Chọn R2 trên 800 trang đầu và kiểm tra trên 200 trang cuối. |

## Kiểm thử và tạo báo cáo

```powershell
& $py -m pip install -r 02_code/requirements-v31.txt -r 02_code/requirements-notebooks.txt
& $py -X utf8 -m unittest discover -s 02_code/tests
& $py -X utf8 02_code/build_report.py
```

[build_report.py](02_code/build_report.py) chấm lại cả hai tập và đối chiếu kết quả trước khi tạo [report.pdf](report.pdf). Dùng Windows có Segoe UI và SimHei, hoặc truyền `--fonts` tới thư mục chứa `segoeui.ttf`, `segoeuib.ttf` và `simhei.ttf`. Gói Kaggle gốc, ảnh, nhãn, cache và checkpoint huấn luyện không nằm trong Git.

Tham khảo [M5HisDoc](https://github.com/HCIILAB/M5HisDoc), [PP-OCRv6](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html) và [PaddleOCR v3.7.0](https://github.com/PaddlePaddle/PaddleOCR/tree/v3.7.0).
