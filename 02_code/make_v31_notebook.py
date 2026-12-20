"""Đóng gói mã V3.1 đã kiểm thử vào một notebook Kaggle độc lập."""
import hashlib
import json
from pathlib import Path

import nbformat as nb

from check_freeze import verify_code
from v31_bundle import source_files

CODE = Path(__file__).resolve().parent
DEST = CODE / "notebooks/05_kaggle_v31.ipynb"


def build_notebook():
    verify_code()
    cells = []

    def add(content, *, markdown=False, hidden=False):
        make = nb.v4.new_markdown_cell if markdown else nb.v4.new_code_cell
        cell = make(content.strip(), id=f"v31-{len(cells):02d}")
        if hidden:
            cell.metadata["jupyter"] = {"source_hidden": True}
        if not markdown:
            compile(cell.source, str(DEST), "exec")
        cells.append(cell)

    add("""
# SN14 · V3.1 · Tinh chỉnh bộ nhận dạng trên M5HisDoc-R

Giao thức B. Giữ nguyên detector, thứ tự đọc V2 và từ điển 18.708 ký tự. Notebook tự chứa mã nguồn,
dùng một GPU T4 và không cần chạy notebook 01–04 trước. **Không đọc ảnh hoặc nhãn test.**

1. Bật **Internet**, chọn **GPU T4** và gắn M5HisDoc đã giải nén ở chế độ riêng tư.
2. Chạy **Run All** với `MODE = "pilot"` trước để thử đường chạy. Kiểm tra bảng AR cuối và thời gian.
3. Đổi thành `MODE = "full"`, chạy lại từ đầu. Hai chế độ có thư mục riêng.
4. Tải `SN14_v31_full.zip` từ Output. Giữ ZIP riêng tư vì có trọng số và văn bản dự đoán.

Trong cùng phiên, chạy lại ô bị ngắt. Lệnh huấn luyện tiếp tục từ cuối epoch đã ghi xong.
Nếu đã tải được gói `.training.zip`, có thể giải nén, gắn thư mục làm dữ liệu riêng và đặt
`RESTORE_ROOT` để chấm tiếp trong phiên khác. Chỉ dùng gói bạn tự tạo bằng đúng notebook này.
""", markdown=True)
    add("""
from pathlib import Path
import csv, hashlib, json, os, shutil, sys

MODE = "pilot"             # "pilot" hoặc "full"
DATA_ROOT = None           # Có thể đặt trực tiếp đường dẫn chứa split_train.txt
RESTORE_ROOT = None        # Thư mục đã giải nén chứa training/summary.json, hoặc None để huấn luyện
BATCH_SIZE = 8 if MODE == "pilot" else 16
EPOCHS = 3                 # Chỉ dùng khi MODE = "full"
LR = 1e-5
DEVICE = "gpu:0"
if not (3, 11) <= sys.version_info[:2] <= (3, 13):
    raise RuntimeError("Notebook V3.1 dùng Python 3.11–3.13")
if MODE not in ("pilot", "full") or BATCH_SIZE < 1 or EPOCHS < 1:
    raise ValueError("Kiểm tra MODE, BATCH_SIZE và EPOCHS")
if DATA_ROOT is None:
    roots = [p.parent for p in Path("/kaggle/input").rglob("split_train.txt")
             if (p.parent / "M5HisDoc_regular/label_textline").is_dir()]
    if len(roots) != 1:
        raise ValueError(f"Tìm thấy {roots}. Hãy đặt DATA_ROOT trong ô này.")
    DATA_ROOT = roots[0]
DATA = Path(DATA_ROOT).expanduser().resolve()
for required in ["split_train.txt", "split_val.txt", "split_test.txt",
                 "M5HisDoc_regular/images", "M5HisDoc_regular/label_textline"]:
    if not (DATA / required).exists():
        raise FileNotFoundError(DATA / required)
ROOT = Path("/tmp/sn14_v31")
ROOT.mkdir(parents=True, exist_ok=True)
WORK = ROOT / "runs" / MODE
if RESTORE_ROOT is not None:
    saved = Path(RESTORE_ROOT).resolve()
    previous = json.loads((saved / "training/summary.json").read_text("utf-8"))
    checkpoint_hash = previous["best"]["sha256"]
    if len(checkpoint_hash) != 64 or any(c not in "0123456789abcdef" for c in checkpoint_hash):
        raise ValueError("Mã băm checkpoint không hợp lệ")
    WORK = ROOT / "restored" / MODE / checkpoint_hash[:16]
OUT = Path("/kaggle/working") / f"SN14_v31_{MODE}.zip"
small = MODE == "pilot"
train_pages, dev_pages, dev_lines, epochs = (30, 20, 128, 1) if small else (2000, 800, 2048, EPOCHS)
limits = ["--limit", "5"] if small else []
print(DATA, MODE, train_pages, "trang train,", dev_lines, "dòng dev,", epochs, "epoch")
""")
    add("## 1. Khôi phục mã và tạo môi trường GPU riêng\n"
        "Mã được nhúng trong ô thu gọn. Môi trường Paddle riêng giúp tránh xung đột PyTorch/NCCL của Kaggle.",
        markdown=True)
    sources = {name: (CODE / name).read_text(encoding="utf-8") for name in source_files()}
    payload = json.dumps(sources, ensure_ascii=False, sort_keys=True, indent=1)
    checksum = hashlib.sha256(payload.encode()).hexdigest()
    add(f"SOURCE_JSON = {payload!r}\nSOURCE_SHA256 = {checksum!r}\n" + """
if hashlib.sha256(SOURCE_JSON.encode()).hexdigest() != SOURCE_SHA256:
    raise ValueError("Mã nhúng bị thay đổi")
for name, code in json.loads(SOURCE_JSON).items():
    target = ROOT / "02_code" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_text(encoding="utf-8") != code:
        raise ValueError(f"{target} khác bản nhúng. Dùng phiên Kaggle mới.")
    target.write_bytes(code.encode("utf-8"))
print("Mã V3.1", SOURCE_SHA256[:16])
""", hidden=True)
    setup = sources["notebooks/kaggle_gpu_setup.py"]
    # Dùng cùng bản Paddle/CUDA như notebook 04. Bỏ hàm call mặc định vì CLI V3.1 khác.
    setup = setup[setup.index("import os"):setup.index("def call(")]
    add(setup + """
run_logged("recognition-deps", [*pip_cmd, "scikit-image==0.25.2", "scipy>=1.14,<2",
                                "PyYAML>=6,<7", "opencv-contrib-python==4.10.0.84",
                                "numpy==2.3.5", "Pillow==12.1.0"])

def run(script, *args):
    run_logged(Path(script).stem, [PY, "-B", "-X", "utf8", "-u",
               str(ROOT / "02_code" / script), *map(str, args)])

if RESTORE_ROOT is None:
    run("v31_fetch.py")
run("check_freeze.py", "--check-models")
""")
    add("""
## 2. Chuẩn bị ảnh dòng

Chỉ dùng nhãn train và phần phát triển của validation. Lọc cả dòng nếu có ký tự ngoài từ điển
hoặc quá 23 chữ vì NRTR cần hai vị trí biên. Các nguyên nhân loại trừ được đếm riêng. Bộ chấm
toàn trang ở bước 4 giữ tất cả ký tự và mọi trang. 200 trang validation cuối không tham gia chọn checkpoint.
""", markdown=True)
    add("""
if RESTORE_ROOT is None:
    run("v31_prepare.py", "--data-root", DATA, "--work-dir", WORK,
        "--paddle-root", ROOT / ".cache/PaddleOCR-v3.7.0", "--train-pages", train_pages,
        "--val-pages", dev_pages, "--val-lines", dev_lines)
else:
    info = json.loads((saved / "data/manifest.json").read_text("utf-8"))
    if (info["train_pages"], info["val_pages"]) != (train_pages, dev_pages):
        raise ValueError("MODE khác với gói đã lưu")
    best_epoch = int(previous["best"]["epoch"])
    for rel in ("data/manifest.json", "training/summary.json", f"training/epoch_{best_epoch:02d}.pdparams",
                "export/source.json", "export/inference.yml", "export/inference.json", "export/inference.pdiparams"):
        (WORK / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(saved / rel, WORK / rel)
manifest = json.loads((WORK / "data/manifest.json").read_text("utf-8"))
print("Số dòng huấn luyện", manifest["train"]["kept"], "| số dòng dev", manifest["val"]["kept"])
""")
    add("""
## 3. Fine-tune và xuất mô hình

Tối ưu CTC + NRTR, cố định thống kê BatchNorm gốc, lưu trạng thái mỗi epoch và chọn epoch có AR dòng dev cao nhất.
Epoch 0 là mốc trước huấn luyện. AR dòng trên mẫu được lọc chỉ dùng để chọn checkpoint.
ZIP tạm ở cuối bước này lưu mô hình đã xuất và trọng số tốt nhất, phòng khi phiên bị ngắt khi chấm trang.
""", markdown=True)
    add("""
if RESTORE_ROOT is None:
    run("v31_train.py", "--work-dir", WORK, "--device", DEVICE, "--epochs", epochs,
        "--batch-size", BATCH_SIZE, "--lr", LR, "--resume")
summary = json.loads((WORK / "training/summary.json").read_text("utf-8"))
for row in summary["history"]:
    print(f"Epoch {row['epoch']}  AR dòng dev {row['dev_line_ar']:.3f}%")
print("Epoch đã chọn", summary["best"]["epoch"])
if summary["dev_delta_pp"] <= 0:
    print("AR dòng chưa tăng. Hãy xem thêm AR toàn trang trước khi kết luận.")
run("v31_bundle.py", "--work-dir", WORK, "--training-only", "--output", OUT.with_suffix(".training.zip"))
""")
    add("""
## 4. So sánh OCR nguyên trang

Ba bản chép dùng cùng vùng phát hiện. **native** dùng nhận dạng gốc và thứ tự mặc định.
**v2** dùng nhận dạng gốc với đồ thị V2. **v31** thay bộ nhận dạng, giữ nguyên đồ thị.
Đọc hàng `val` để so sánh cả tập và hàng `check_200` để xem phần không dùng khi chọn epoch.
""", markdown=True)
    add("""
run("v31_validate.py", "--work-dir", WORK, "--data-root", DATA, "--device", DEVICE, *limits)
result = WORK / "validation" / ("val_5" if small else "val_all")
with (result / "comparison.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
for row in rows:
    print(f"{row['split']:10s}  {row['method']:7s}  AR {row['ar_percent']}%  Δ V2 {row['delta_vs_v2_pp']} điểm %")
if small:
    print("Đây là kiểm thử 5 trang. Chuyển MODE sang full để chạy thí nghiệm chính.")
""")
    add("## 5. Lưu gói kết quả\nTải ZIP cuối cùng. Gói này đã bao gồm cả checkpoint và bản xuất dùng suy luận.",
        markdown=True)
    add("""
run("v31_bundle.py", "--work-dir", WORK, "--output", OUT, *limits)
print(OUT, f"{OUT.stat().st_size/1e6:.1f} MB")
""")
    book = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    nb.validate(book)
    return book


if __name__ == "__main__":
    DEST.write_text(nb.writes(build_notebook())+"\n", encoding="utf-8", newline="\n")
    print(DEST)
