# Chạy lại và lưu kết quả

## Môi trường baseline đã chạy

| Thành phần | Phiên bản / thiết lập |
|---|---|
| Runtime | Kaggle Linux, Python 3.13.16 |
| GPU dùng suy luận | Một Tesla T4, `gpu:0` |
| Paddle GPU | 3.2.0, wheel CUDA 11.8 |
| PaddleOCR / PaddleX | 3.7.0 / 3.7.0 |
| RapidFuzz | 3.14.7 |
| PyTorch / torchvision / torchaudio | CPU wheels 2.9.1 / 0.24.1 / 2.9.1 |
| Engine | `paddle_static` |

PyTorch CPU dùng để tránh xung đột NCCL khi ModelScope kéo theo torch; OCR vẫn chạy bằng Paddle GPU.
Notebook có kiểm tra import và phép tính GPU trước khi tải model. Nếu kernel đã nạp thư viện cũ, restart theo thông báo.
Notebook là nguồn cài đặt GPU; không cài Paddle bằng `requirements.txt` của phần chấm điểm.

## Notebook baseline

- Bắt đầu với `MODE="smoke"`, 10 trang validation. Smoke đã chạy không đại diện cho toàn tập.
- `MODE="validation"`: đủ 1.000 trang validation để đánh giá các cải tiến.
- `MODE="test"`: đủ 1.000 test R khi cấu hình đã khóa.
- Giữ `DATA_ROOT_HINT=None` nếu chỉ gắn một bản dataset đúng cấu trúc; nếu nhiều bản thì điền rõ đường dẫn.
- Lưu ZIP output và Save Version kèm outputs. Đầu ra nằm trong `/kaggle/working/ppocrv6_baseline/<run>`.

## Chấm lại từ predictions

`src/evaluate_ar.py` giữ helper/bộ chấm từ notebook đã sửa; CLI thêm thiết lập UTF-8 để in tiếng Việt trên Windows. CLI không cần Paddle/GPU:

```bash
python src/evaluate_ar.py --run-dir outputs/<run> --data-root /path/to/M5HisDoc
```

CLI này ghi lại `04_results/` của run. Dùng trên bản sao nếu cần giữ nguyên kết quả trước đó.
Để kiểm tra mà giữ nguyên bảng cũ, dùng audit độc lập:

```bash
python scripts/audit_ppocrv6_run.py --run-dir outputs/<run> --data-root /path/to/M5HisDoc --out outputs/<run>_audit
```

Audit này yêu cầu đủ 1.000 ID chính thức của split, không dành cho smoke 10 trang.
Nó dùng thuật toán bit-vector độc lập và thư viện chuẩn Python để tính edit distance.
Các đường căn chỉnh tối ưu có thể cho S/D/I riêng khác nhau; tổng S+D+I và AR phải khớp.

## Thành phần của một run cần giữ

| Tệp/thư mục | Mục đích |
|---|---|
| `run_metadata.json` | Run ID, cấu hình, phiên bản, checkpoint/image hashes |
| `01_data/evaluation_ids.txt` | ID đã dùng |
| `02_code/` | Bộ chấm, cấu hình resolve, dependencies thực tế |
| `03_predictions/ppocrv6_baseline.jsonl` | Prediction/box/confidence mỗi trang |
| `04_results/` | Summary, per-page, GT/prediction comparison |
| `pages/`, `logs/`, `visualizations/` | Resume và phân tích |

Không chỉ giữ hình chụp bảng điểm. Khi phiên Kaggle mới mất `/kaggle/working`, Add Input saved outputs
hoặc giải nén ZIP cũ rồi trỏ `--run-dir` vào thư mục có `run_metadata.json`.
