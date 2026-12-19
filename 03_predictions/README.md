# Dự đoán chính thức

Sau khi khóa phương pháp trên validation, chạy `predict.py --split test` theo README gốc. Hai tệp `ppocrv6_baseline.jsonl` và `proposed_method.jsonl` sẽ xuất hiện tại đây cùng cấu hình và mã băm. Mỗi dòng là một đối tượng JSON UTF-8 chứa `page_id` và `text` toàn trang. Giữ nguyên chuỗi rỗng nếu mô hình không phát hiện chữ.

Kết quả thử trên validation được tách riêng trong `runs/val_5/03_predictions/`. Không chép các tệp đó vào thư mục này.
