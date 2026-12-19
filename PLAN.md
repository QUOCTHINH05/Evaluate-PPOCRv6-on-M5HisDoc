# Kế hoạch thực nghiệm SN14 · OCR toàn trang tiếng Trung

**Câu hỏi nghiên cứu.** Trên M5HisDoc-R, nếu giữ nguyên các vùng và chuỗi do PP-OCRv6 Medium dự đoán, việc gom các đoạn thành cột dọc và đọc từ phải sang trái có làm tăng AR trung bình trang so với thứ tự mặc định không?

**Tiêu chí chính.** ΔAR = AR đề xuất − AR gốc, tính bằng điểm phần trăm trên cùng 1.000 trang test R. Theo hướng 1, ΔAR > 0 là điều kiện xét cải tiến. Mốc Zhang et al. (2026), Bảng 1(a), là 94,38%. Chỉ kết luận vượt công bố khi cao hơn mốc đó và điều kiện so sánh tương đương. Mốc 93,76% trong hướng 2 dành cho nhóm dùng mô hình khác.

## Lịch đề xuất trong 10 buổi

Có thể phân vai theo ba phần dữ liệu và đo lường, mô hình, phân tích và báo cáo. Nếu nhóm có hai người thì cùng kiểm tra bước chấm và báo cáo. Mỗi buổi kết thúc bằng một sản phẩm kiểm tra được.

| Buổi | Việc cần làm | Sản phẩm và điều kiện chuyển bước |
|---|---|---|
| 1 | Đọc đề, xác nhận giao thức B, kiểm tra các split chính thức, đặt đường dẫn và môi trường. | 2.000 train, 1.000 val, 1.000 test R, các tập rời nhau. Lưu nguyên thứ tự ID. Chỉ dùng R trong thí nghiệm này. |
| 2 | Kiểm thử đọc nhãn nhiều đỉnh, chuẩn hóa Unicode, S/D/I và ghép cặp theo ID. | Chạy hết unit test. Dự đoán rỗng đạt 0 với nhãn có chữ, thiếu ID phải dừng, phép trung bình cho mỗi trang trọng số như nhau. |
| 3 | Chạy thử PP-OCRv6 Medium trên 5 trang đầu val. Kiểm tra trực quan vùng chữ và thứ tự gốc. | Lưu JSONL, cấu hình, phiên bản, thời gian, checksum checkpoint và kết quả theo trang. Dùng thời gian thực đo để ước lượng tài nguyên. |
| 4 | Dùng lại chính các vùng dự đoán để thử quy tắc đọc cột. Kiểm tra ảnh dọc, ngang và tiêu đề. | Hai chuỗi trên cùng trang phải có cùng tập ký tự kể cả số lần xuất hiện sau bỏ khoảng trắng. Đối chiếu thủ công vài ví dụ. |
| 5 | Mở rộng lên toàn bộ val. So sánh thứ tự gốc với chỉ sắp theo tâm x giảm dần, sau đó thêm gom cột và giữ dòng ngang. | Bảng thực nghiệm tách tác dụng từng thay đổi, số trang tăng/giảm/không đổi, tỷ lệ trang rỗng. |
| 6 | Thử ít cấu hình trên val, dùng lại cache OCR. Xem lỗi ở trang có chú thích, cột bị tách và nhiều khối. | Thử ngưỡng diện tích dọc 0,45 / 0,55 / 0,70 và dung sai cột 0 / 0,35 / 0,55 / 0,75 lần độ rộng trung vị, cố định tỷ lệ cao/rộng 1,5. Ghi AR từng cấu hình. |
| 7 | Chọn theo AR trung bình val, nếu hòa ưu tiên quy tắc đơn giản hơn. Kiểm tra nhóm trang bị giảm điểm. | Chốt cấu hình và phiên bản mã. Nếu chưa có lợi ích trên val, quay lại phân tích lỗi trước khi mở test. |
| 8 | Chạy cả hai đầu ra cho toàn bộ test R trong cùng điều kiện. Chỉ nạp ảnh khi dự đoán. | Đủ đúng 1.000 ID mỗi JSONL, không lặp. Giữ trang rỗng. Lỗi phần mềm cần chạy tiếp sau khi sửa, không thay bằng trang rỗng. |
| 9 | Chấm một lần khi đã khóa phương pháp, kiểm tra lại bằng cùng mã từ JSONL. | Bảng AR, ΔAR, lỗi theo trang. Không chọn lại tham số sau khi xem test. Chọn ví dụ tiến bộ, suy giảm và lỗi còn tồn tại, ghi ID, nhãn và cả hai dự đoán. |
| 10 | Hoàn thiện báo cáo, rà môi trường chạy lại và đóng gói. | Đối chiếu CSV với PDF, điền thành viên/MSSV, đặt tên SN14_MSSV1_MSSV2.zip theo số người, bỏ ảnh, nhãn gốc, cache, .venv và bản chạy thử. |

## Thiết kế có đối chứng

1. **Gốc.** Ảnh nguyên trang → bộ phát hiện → bộ nhận dạng → nối các vùng theo đúng thứ tự API trả về. Tắt xoay tài liệu, sửa cong và phân loại hướng dòng trong cả hai hệ. Không tinh chỉnh.
2. **Đề xuất.** Tính hình hộp bao từng vùng OCR. Chỉ áp dụng khi diện tích hộp dọc đủ lớn trong tổng diện tích hộp. Tìm dải trắng ngang để tách các khối chữ xếp trên và dưới. Trong mỗi khối, giữ vị trí các dòng ngang rõ rệt, gom các vùng còn lại theo tâm x, đọc cột từ phải sang trái và từng cột từ trên xuống. Giữ nguyên chữ trong mỗi vùng. Không suy ra thứ tự từ tên trang, văn bản nhãn hay tọa độ nhãn.
3. **Giới hạn.** Đổi thứ tự không khôi phục dòng bị bỏ sót hay sửa chữ nhận sai. Bố cục nhiều khối và chú thích có thể làm giảm AR. Nếu vấn đề chính nằm ở phát hiện, thử thay riêng độ phân giải hoặc ngưỡng phát hiện trên val và báo cáo riêng chi phí. Nếu cần huấn luyện sau này, chỉ dùng train, giữ R/H cùng ID cùng split.
4. **Kỷ luật đánh giá.** Đọc GT theo thứ tự các dòng trong tệp, chỉ loại khoảng trắng kể cả xuống dòng. Không chuẩn hóa NFKC, không chuyển phồn thể, không xóa dấu câu. Với từng trang tính 100 × (1 − (S + D + I) / N), rồi lấy trung bình số học. Không chặn AR âm. N = 0 cần kiểm tra dữ liệu.

## Cách đọc kết quả

- ΔAR dương trên vài trang val là tín hiệu để kiểm tra trên nhiều kiểu trang hơn. Các trang đầu theo ID có thể cùng nguồn sách.
- Dùng chênh lệch trên từng cặp trang để chọn ví dụ. Tách lỗi đảo cột, sai ký tự gần hình, bỏ sót và chèn thừa bằng cách xem ảnh thật cùng chuỗi. Phép căn chỉnh có thể biểu diễn đảo cột bằng nhiều phép thay thế.
- Báo cáo cả trường hợp cải tiến thất bại. Nếu đủ điều kiện xét điểm cộng, ghi rõ chênh lệch với PP-OCRv6 tự chạy, gửi bảng cùng cấu hình, mã chấm và dự đoán cho người phụ trách lớp.

## Tiến độ sau lần chạy thử

- Đã thực hiện buổi 1–4 và kiểm tra mã thử tham số trên 5 trang val. Đã thấy lỗi đọc xen kẽ các khối ở `image_1001` và `image_1002`. Bổ sung một biến thể tách khối trước khi gom cột để so sánh với 12 cấu hình gom cột.
- Buổi 5 bắt đầu bằng việc kiểm tra trên các trang chưa xem của validation. Ưu tiên kiểm tra thêm trang có tiêu đề, ghi chú, chữ ngang và trang có số ký tự dự đoán thấp như `image_1003`. Đánh giá cả 1.000 trang val trước khi quyết định cấu hình cuối.
- Chưa sử dụng nhãn test và chưa khóa tham số. Các số đo ban đầu chỉ dùng để phát triển phương pháp.

Tham chiếu yêu cầu ở trang 1–4 của Guideline.pdf. Các lệnh chạy và nguồn kỹ thuật nằm trong README.md.
