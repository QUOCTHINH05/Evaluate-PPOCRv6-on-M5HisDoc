# Cộng tác trong nhóm

## Quy trình

1. Tạo issue ghi câu hỏi thí nghiệm, người phụ trách và đầu ra dự kiến.
2. Tạo branch riêng, ví dụ `feature/reading-order`, `experiment/detection-resolution`, `docs/report`.
3. Chạy smoke/validation thích hợp; ghi cấu hình và kết quả theo [mẫu](docs/EXPERIMENT_TEMPLATE.md).
4. Commit theo từng thay đổi, dùng thông điệp ngắn rõ nghĩa bằng tiếng Anh.
5. Mở pull request mô tả thay đổi, cách kiểm tra và kết quả. Một thành viên khác review trước khi merge.

## Các điểm phải giữ

- Dùng một bộ chấm chung. Giữ AR âm và mọi ID, kể cả dự đoán rỗng.
- Test GT chỉ dùng để chấm. Không dùng GT để crop, lọc box hoặc chọn thứ tự dự đoán cho giao thức B.
- Tham số/cấu hình/checkpoint được chọn trên validation. Kết quả test baseline đã được xem để audit; ghi nhận điều này khi mô tả quá trình nghiên cứu.
- Không sửa chữ hoặc loại nội dung bằng đáp án để nâng AR.
- Mỗi cấu hình có run ID riêng. Không trộn predictions của hai cấu hình hoặc ghi đè kết quả baseline đã xác minh.
- Giữ raw predictions/box/confidence ở kho output dùng chung hoặc Kaggle saved outputs; ghi vị trí trong hồ sơ thí nghiệm.
- Không commit ảnh/nhãn GT, trọng số, token, đường dẫn cá nhân hoặc notebook có output lớn.
- Trước commit notebook, xóa outputs/execution count và giữ cấu hình mặc định smoke.

## Trước khi mở PR

- Mã/CLI liên quan chạy được; kiểm tra theo mức thay đổi thực tế.
- Có hướng dẫn tái lập nếu thay tham số hay phụ thuộc.
- Có bảng validation khi PR tuyên bố cải thiện chất lượng.
- Không cập nhật test để chọn cấu hình sau khi đã xem điểm test.
- Thành viên cập nhật người phụ trách/trạng thái trong issue; không ghi sẵn tên người chưa nhận việc.
