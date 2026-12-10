# Kế hoạch làm việc

## Đã có

- Notebook baseline PP-OCRv6 medium chạy được trên Kaggle.
- Sửa và kiểm tra parser polygon GT; thống nhất chuẩn hóa và AR macro.
- Baseline test R: 13,9458%, đủ 1.000 trang, audit độc lập khớp toàn bộ.
- Chẩn đoán smoke 10 validation: giữ nguyên prediction và chỉ sắp xếp hình học đưa AR từ 18,4688% lên 44,1365%.
  Đây là phép thử chẩn đoán, chưa phải phương pháp cuối. Một số trang nhiều khối còn giảm điểm.

## Công việc tiếp theo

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

## Điểm cần kiểm chứng

- Sắp xếp toàn trang theo x không đủ cho vùng phụ, hai trang đối diện, chú thích, bảng và cột kép.
- Text thật ngoài phạm vi nhãn có thể tạo insertion; không tự dùng GT để lọc text đó.
- 24 trang test âm không giải thích toàn bộ AR thấp: median test khoảng 10,33%.
- Chưa có ablation để kết luận UVDoc/orientation là nguyên nhân chính.
- Giữ test baseline cố định; chọn thay đổi trên validation, ghi rõ test đã được xem để audit.
