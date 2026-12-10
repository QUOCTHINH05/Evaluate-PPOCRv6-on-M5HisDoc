# Dữ liệu M5HisDoc

Thư mục này chỉ lưu metadata và các split IDs để mọi thành viên dùng cùng tập ảnh.
Truy cập dữ liệu theo hướng dẫn của nguồn M5HisDoc và nguồn lớp học hiện có.

## Cấu trúc dataset root

| Đường dẫn tương đối | Nội dung |
|---|---|
| `split_train.txt` | 2.000 page ID |
| `split_val.txt` | 1.000 page ID |
| `split_test.txt` | 1.000 page ID |
| `M5HisDoc_regular/images/` | 4.000 ảnh R |
| `M5HisDoc_regular/label_textline/` | Nhãn dòng R |
| `M5HisDoc_regular/label_char/` | Nhãn ký tự R |
| `M5HisDoc_hard/` | Phiên bản H, nếu sử dụng |
| `char_dict.txt` | Từ điển dataset |

`data/splits/*.txt` là bản sao các danh sách chính thức đã dùng. Giữ nguyên ID và thứ tự.
Train/validation/test không giao nhau. Nếu dùng H để huấn luyện, H và R của cùng ID phải cùng split.

## Định dạng nhãn dòng

Mỗi dòng: `x1,y1,...,xK,yK,text`, số tọa độ thay đổi theo polygon.
Đã kiểm tra bản R hiện có: các dòng có 8–40 tọa độ, không chỉ 8; text không có dấu phẩy ASCII.
Parser dùng `rsplit(',', 1)`, kiểm tra mọi trường phía trước là số hữu hạn, số lượng chẵn và ít nhất 8 tọa độ.
Nếu bản dữ liệu khác có dấu phẩy ASCII trong text, parser sẽ báo lỗi; cần xác minh schema thay vì tự cắt chữ.
GT được ghép theo thứ tự dòng trong nhãn, giữ nguyên Unicode, không tự sắp lại bằng hình học.

## Đường dẫn cho từng máy

Sao chép `configs/paths.example.json` thành `configs/paths.local.json` và thay đường dẫn.
File này chỉ là mẫu ghi nhận cấu hình, các CLI hiện nhận `--data-root`/`--run-dir` trực tiếp.
Trong notebook sửa `DATA_ROOT_HINT` khi cần. Dataset root không phải riêng thư mục `images/`.

Không cần copy dataset vào repository. Khi dùng Kaggle, Add Input dataset riêng và kiểm tra đủ split.
