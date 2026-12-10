# Kết quả đã xác minh

`experiments.csv` là bảng tổng hợp. `baseline_test_R/` giữ nguyên hai tệp audit người dùng đã chạy và cung cấp.

| Chỉ số | Giá trị |
|---|---:|
| AR macro test R | 13,945796895930343% |
| AR micro (chẩn đoán) | 14,052387949631362% |
| Số trang | 1.000 |
| Trang âm | 24 |
| Runtime error / empty | 0 / 0 |
| Page mismatch | 0 |
| GT / prediction / raw join | Khớp toàn bộ |

Run ID: `a164941873446922a046daf571e388f71e8795c9f2a42a891b7d714d4f6d985d`.
Macro là chỉ số báo cáo chính. Điểm thấp không phải bằng chứng bộ chấm sai; audit độc lập đã tái lập đúng.
Audit kiểm tra tính nhất quán của ID, GT, text và khoảng cách; không thay kiểm tra chất lượng detector/recognizer.

Repository chỉ chứa bảng audit nhỏ; predictions JSONL, ảnh, trọng số và output đầy đủ nằm ngoài Git.
Thành viên cần chia sẻ ZIP `test_R_1000_a16494187344.zip` hoặc saved output Kaggle để tái audit.
Chưa có URL output chung của nhóm trong bản khởi tạo; người giữ output bổ sung vị trí qua hồ sơ thí nghiệm.
