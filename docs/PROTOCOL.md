# Giao thức B: OCR toàn trang

Nguồn yêu cầu: [Guideline.pdf](Guideline.pdf), đặc biệt trang 2.

1. Input của hệ thống là ảnh nguyên trang. Hệ thống tự phát hiện, nhận dạng và dự đoán thứ tự đọc.
2. Baseline và phương pháp đề xuất dùng cùng danh sách ảnh.
3. GT chỉ được đọc tại bước tạo đáp án/chấm, không được truyền vào suy luận.
4. Bỏ Unicode whitespace trong GT/prediction; giữ thứ tự ký tự, dấu câu, phồn thể, dị thể và code point ngoài BMP.
5. Căn chỉnh bằng Levenshtein cấp ký tự: `AR_i = 100 * (1 - (S_i + D_i + I_i) / N_i)`.
6. Chỉ số chính là trung bình AR từng trang trên đủ 1.000 trang test R. Micro là chỉ số phụ, không thay macro.
7. AR âm là hợp lệ khi edit distance > N. Không chặn về 0, không bỏ các trang âm.
8. Thiếu/thừa/trùng ID là lỗi. Lỗi runtime phải có bản ghi và cần xử lý trước kết quả cuối; không loại khỏi mẫu số.

## Baseline đã dùng

`PP-OCRv6_medium_det` + `PP-OCRv6_medium_rec`, giữ thứ tự `rec_texts` pipeline trả về rồi nối bằng xuống dòng.
Mặc định thực tế của run bật document orientation, UVDoc unwarping và textline orientation.
Cấu hình resolve được giữ trong `configs/baseline_ppocrv6_medium.json`.
Nếu thay thứ tự đọc hoặc tiền/hậu xử lý, ghi thành phương pháp khác và run khác.

## Parser GT đã sửa

Không dùng `split(',', 8)`: polygon nhiều điểm sẽ lọt tọa độ vào văn bản GT.
Parser hiện dùng text ở trường cuối với kiểm tra tọa độ. Smoke `image_1007` có GT đúng 771 ký tự;
parser cũ từng tính nhầm thành 28.147. Baseline test đã dùng parser sửa và đã qua audit 1.000 trang.
