# SN14 · OCR toàn trang tiếng Trung trên M5HisDoc-R

**Giao thức B, hướng 1** · So sánh PP-OCRv6 Medium với cùng mô hình sau khi sắp xếp các vùng chữ theo cột. Mục tiêu là tăng AR trung bình trên 1.000 trang test R. Bản này dành cho giai đoạn thử nghiệm và chọn cấu hình trên validation.

**Tên nhóm** · [Điền tên nhóm]  
**Thành viên và MSSV** · [Điền họ tên, MSSV từng người]

- [Kế hoạch 10 buổi](PLAN.md) gồm thiết kế thí nghiệm, cách chọn cấu hình và điều kiện hoàn tất.
- [Báo cáo nháp](report.pdf) trình bày thử nghiệm ban đầu và sơ đồ thứ tự đọc. Thay bằng báo cáo chính thức sau khi chấm test.
- [Notebook 01](02_code/notebooks/01_baseline.ipynb) chạy bản gốc. [Notebook 02](02_code/notebooks/02_proposed.ipynb) chạy bản đề xuất và đối chiếu AR. Chạy theo thứ tự 01 → 02, từ trên xuống.

### Kết quả thăm dò

Đã chạy trên **5 trang đầu validation** từ `image_1000` đến `image_1004`. Mạng OCR chạy một lượt trên CPU trong khoảng 466 giây, chưa tính khởi tạo. Thời gian thay đổi theo độ phân giải.

| Cách ghép vùng | AR trung bình trang |
|---|---:|
| PP-OCRv6 Medium nguyên thứ tự | 11,73% |
| Sắp theo tâm x giảm dần | 47,68% |
| Gom cột và giữ dòng ngang | 51,03% |
| Tách khối rồi gom cột | **78,35%** |

Nhóm đã dùng chính mẫu này để phát triển cách tách khối. Mức tăng 66,62 điểm phần trăm chỉ mang tính thăm dò. Trên `image_1002`, tách khối giúp AR từ 12,44% lên 94,67% so với chỉ gom cột. Với `image_1003`, cả hai bản chép chỉ có 206 ký tự trong khi nhãn có 380. Việc đổi thứ tự không thể bù lượng chữ bị thiếu. **Chưa chạy test.**

## 1. Môi trường và dữ liệu

Chạy PowerShell tại thư mục chứa README. Trên máy hiện tại đã có `.venv`, checkpoint và bộ dữ liệu. Nếu dùng máy mới, tạo môi trường Python 3.12 trước.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r 02_code/requirements-notebooks.txt
```

Nếu chỉ dùng CLI, cài `02_code/requirements.txt`. Để chấm lại từ hai JSONL có sẵn, chỉ cần Python và `rapidfuzz==3.14.3`. Trong VS Code chọn kernel `.venv\Scripts\python.exe`. Với Colab/Kaggle, đặt mã trong thư mục có quyền ghi và khai báo `M5HISDOC_PROJECT`, `M5HISDOC_ROOT` như trong notebook.

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:M5HISDOC_ROOT = "D:\26-27\M5HisDoc\M5HisDoc"
& $py -X utf8 02_code/prepare_data.py
& $py -X utf8 -m unittest discover -s 02_code/tests -v
```

Có thể thay biến môi trường bằng `--data-root "đường_dẫn"` ở từng lệnh. Chọn thư mục có các tệp sau.

```text
M5HisDoc/
├── split_train.txt                2.000 ID
├── split_val.txt                  1.000 ID
├── split_test.txt                 1.000 ID
└── M5HisDoc_regular/
    ├── images/image_1000.jpg
    └── label_textline/image_1000.txt
```

`prepare_data.py` kiểm tra kích thước, ID duy nhất, giao nhau, thứ tự, mã băm của ba danh sách theo bản dữ liệu lớp và sự hiện diện của ảnh R. Mã trang giữ nguyên như tệp chính thức, không thêm đuôi. Bản H chưa được dùng. Nếu huấn luyện với H sau này, giữ các biến thể của cùng ID trong cùng split.

## 2. Chạy thử

```powershell
& $py -X utf8 02_code/predict.py --split val --limit 5 --method both --device cpu
& $py -X utf8 02_code/evaluate_ar.py --split val --limit 5
& $py -X utf8 02_code/sweep_val.py --limit 5 --device cpu
```

Mở [bảng validation](runs/val_5/04_results/comparison.csv), [điểm từng trang](runs/val_5/04_results/per_page.csv) và [thử nghiệm tham số](runs/val_5/04_results/order_sweep.csv). Hai JSONL ở `runs/val_5/03_predictions/`. Các tệp `.meta.json` ghi thiết bị, phiên bản thực tế, cấu hình, SHA-256 trọng số, đầu vào, dự đoán và thời gian chạy OCR không tính khởi tạo. Có thể chạy tách bằng `--method baseline` rồi `--method proposed` như hai notebook.

### Thiết kế

| Thành phần | Cách thực hiện |
|---|---|
| Môi trường thử | Python 3.12.3, PaddlePaddle CPU 3.2.2, PaddleOCR 3.7.0, PaddleX 3.7.2, RapidFuzz 3.14.3 |
| Mô hình | `PP-OCRv6_medium_det` và `PP-OCRv6_medium_rec`. Chọn Medium vì hỗ trợ cả phồn thể và giản thể. Không tinh chỉnh. |
| Đầu vào chung | Ảnh nguyên trang. Tắt xoay tài liệu, sửa cong, phân loại hướng dòng. Giữ xử lý nội bộ của mô hình theo [cấu hình OCR](02_code/configs/ppocrv6.json). |
| Bản gốc | Nối `rec_texts` theo đúng thứ tự PaddleOCR trả về, dùng xuống dòng giữa các vùng. |
| Bản đề xuất | Dùng `rec_polys` tương ứng để tách khối từ trên xuống, đọc cột phải → trái và trong cột trên → dưới. Giữ nguyên từng chuỗi và vị trí dòng ngang rõ rệt trong từng khối. Xem [mã](02_code/reading_order.py) và [tham số](02_code/configs/proposed.json). |

Hai bản dùng chung đầu ra phát hiện và nhận dạng. Vùng dọc có chiều cao ≥ 1,5 lần chiều rộng. Chỉ đổi thứ tự khi các vùng dọc chiếm ≥ 55% tổng diện tích hộp bao. Gom tâm x trong phạm vi 0,55 lần trung vị chiều rộng hộp dọc tính từ tâm ngoài cùng bên phải của cột. Nếu bằng chứng hướng dọc yếu, giữ thứ tự gốc.

Trước khi gom cột, thuật toán tìm khoảng trống ngang liên tục cao ít nhất một lần trung vị chiều rộng hộp dọc (`band_gap_factor = 1.0`). Chỉ tách khối nếu mỗi khối có ít nhất 3 vùng dọc. Thử riêng bước gom cột bằng `--order-config 02_code/configs/columns.json`. Xem [đối chiếu từng bước](runs/val_5/04_results/ablation_per_page.csv).

Lần đầu cần mạng để PaddleX tải checkpoint vào `.cache/paddlex/official_models` hoặc `PADDLE_PDX_CACHE_HOME/official_models` nếu đã đặt biến này. Kết quả OCR từng ảnh được lưu ở `runs/ocr_cache/` theo thiết bị, phiên bản, cấu hình, trọng số và mã băm ảnh. Chạy lại cùng lệnh sẽ dùng tiếp các trang đã xong. Khi OCR gặp lỗi, lệnh dừng và nêu lỗi. Khi OCR thành công nhưng không phát hiện chữ, tệp dự đoán vẫn có dòng với `"text": ""`.

## 3. Chọn cấu hình trên validation

```powershell
& $py -X utf8 02_code/predict.py --split val --method both --device cpu
& $py -X utf8 02_code/evaluate_ar.py --split val
& $py -X utf8 02_code/sweep_val.py --device cpu
```

Bỏ `--limit` để chạy đủ 1.000 trang val. Đặt `LIMIT = None` ở cả hai notebook nếu dùng giao diện đó. Với máy có GPU tương thích, tạo môi trường riêng, cài [PaddlePaddle GPU](https://www.paddleocr.ai/latest/en/version3.x/paddlepaddle_installation.html) theo CUDA thay cho gói CPU và dùng `--device gpu:0` nhất quán. Máy chạy thử dùng CPU, tốc độ phụ thuộc mạnh vào kích thước trang.

Xem `runs/val_all/04_results/order_sweep.csv`. Mã thử thứ tự gốc, thứ tự tâm x giảm dần, 12 tổ hợp ngưỡng gom cột và một phương án tách khối. Chỉ chọn cấu hình trên toàn bộ val. Lưu bản tham số đã chọn vào `02_code/configs/proposed.json` rồi chạy lại hai lệnh dự đoán và chấm val. Tham số thử có thể truyền bằng `--order-config FILE.json`. Mỗi lần xuất lại sẽ thay kết quả cùng split, giới hạn và phương pháp. Giữ bảng và cấu hình cũ khi cần đối chiếu.

## 4. Đánh giá chính thức khi đã khóa cấu hình

```powershell
& $py -X utf8 02_code/predict.py --split test --method both --device cpu
& $py -X utf8 02_code/evaluate_ar.py --split test
```

Lệnh thứ hai cũng dùng để chấm lại từ tệp dự đoán. Test bắt buộc đủ 1.000 mã và từ chối `--limit`. Hai bản dự đoán chỉ có `page_id` và `text`, một đối tượng JSON UTF-8 trên mỗi dòng. Bộ chấm đối chiếu hai danh sách với ID gốc, kiểm tra thiếu/thừa/lặp, kiểm tra metadata khi có và đảm bảo mỗi ký tự xuất hiện cùng số lần trong hai bản vì thay đổi duy nhất là thứ tự.

**Cách chấm.** Chỉ bộ chấm mở nhãn. Đọc từng hàng theo thứ tự tệp, với ít nhất 8 tọa độ, số lượng chẵn và văn bản ở trường cuối. Bản lớp dùng dấu phẩy ASCII để phân cột. Nếu trường chữ chứa dấu phẩy ASCII cần kiểm tra lại quy cách nhãn. Loại khoảng trắng Unicode và xuống dòng ở cả hai phía. Giữ nguyên dấu câu, biến thể chữ Hán và thứ tự ký tự.

Với mỗi trang, căn chỉnh Levenshtein từ nhãn sang dự đoán. N là số ký tự nhãn. S, D, I lần lượt đếm thay, xóa và chèn. **AR trang (%) = 100 × [1 − (S + D + I) / N]**. Lấy trung bình cộng của các AR trang, không gộp theo tổng ký tự và không chặn điểm âm. Nếu N bằng 0 phải kiểm tra nhãn. ΔAR là AR đề xuất trừ AR gốc theo điểm phần trăm.

## 5. Tệp nộp và tài liệu

| Đường dẫn | Nội dung |
|---|---|
| `README.md`, `report.pdf` | Điền tên nhóm, thành viên, MSSV và hoàn thiện báo cáo sau khi chấm chính thức. |
| `01_data/test_ids.txt` | Đúng danh sách test của bộ dữ liệu. Giữ cả danh sách train và val để chạy lại. |
| `02_code/` | Mã dự đoán, mã chấm, cấu hình, kiểm thử, notebook, tệp thư viện. |
| `03_predictions/ppocrv6_baseline.jsonl`, `03_predictions/proposed_method.jsonl` | Tạo khi chạy test, gửi kèm hai tệp metadata. |
| `04_results/comparison.csv` | Bảng mẫu gồm hàng công bố. Bộ chấm điền kết quả thực và xuất thêm `per_page.csv`, `examples.jsonl`. |

Trước khi nộp, chấm lại hai JSONL rồi đối chiếu PDF với CSV. Hướng 1 xét cải tiến theo ΔAR dương trên test. Mốc Zhang et al. 94,38% dùng để tham khảo theo hướng dẫn trang 3. Không dùng kết quả validation thay điểm test. Mẫu PDF nháp được tạo bằng `02_code/build_draft.py` từ lượt 5 trang trên Windows với phông Segoe UI và SimHei. Mã này chỉ tái tạo bản thử nghiệm.

Đóng gói các tệp nộp trong thư mục `SN14_MSSV1_MSSV2/` theo số người. Loại `.venv/`, `.cache/`, `runs/`, `tmp/`, các thư mục `__pycache__`, ảnh gốc và tệp chứa nhãn trích xuất không cần thiết.

Xem [đề bài](Guideline.pdf), [cấu trúc M5HisDoc](https://github.com/HCIILAB/M5HisDoc), [mô hình PP-OCRv6](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv6/PP-OCRv6.html), [API OCR](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html), [mã nguồn PaddleOCR 3.7.0](https://github.com/PaddlePaddle/PaddleOCR/tree/v3.7.0) và [Zhang et al., Bảng 1(a)](https://asciences.org/index.php/ojs/article/download/107/105#page=3).
