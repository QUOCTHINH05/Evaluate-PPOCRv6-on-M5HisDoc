"""Tạo notebook 07 độc lập. Các ô dùng lại môi trường đã kiểm chứng ở notebook 06."""
import hashlib
import json

import nbformat as nb

from check_freeze import CODE, verify_code
from make_v32_notebook import build_notebook as previous_notebook
from v33_prepare import source_files

DEST = CODE / "notebooks/07_kaggle_v33.ipynb"


def build_notebook():
    verify_code()
    cells = []

    def add(content, markdown=False, hidden=False):
        make = nb.v4.new_markdown_cell if markdown else nb.v4.new_code_cell
        cell = make(content.strip(), id=f"v33-{len(cells):02d}")
        if hidden:
            cell.metadata["jupyter"] = {"source_hidden": True}
        if not markdown:
            compile(cell.source, str(DEST), "exec")
        cells.append(cell)

    add("""
# SN14 · V3.3 · Cân bằng mẫu chữ hiếm trên M5HisDoc-R

**Giao thức B · Chỉ chạy validation · Một GPU T4**. Hai nhánh học tiếp từ B2 của notebook 06.
U lấy mẫu đều, R tăng tỷ lệ dòng có chữ hiếm. Cả hai giữ nguyên 19.170 chữ, detector và thứ tự đọc V2.

1. Bật **Internet**, chọn **GPU T4** và gắn M5HisDoc đã giải nén.
2. Gắn output `SN14_v32_full.zip` của notebook 06 hoặc dataset riêng tư chỉ chứa
   `B/stage_2.pdparams` từ gói đó. Chỉ cần một nguồn. Mã nguồn đã được nhúng.
3. Chạy thử với `MODE = "pilot"`. Đặt **`MODE = "full"`** rồi **Run All** để chạy 2.700 bước
   mỗi nhánh và chấm 1.000 trang validation. Các chế độ có thư mục riêng.
4. Tải **`SN14_v33_full.zip`** từ Output để đối chiếu trước khi chốt cấu hình cho test.
   Giữ gói riêng tư vì chứa trọng số và dự đoán.

Có thể chạy lại ô bị ngắt trong cùng phiên. Muốn chấm ở phiên mới, gắn lại M5HisDoc và
gói dự phòng `SN14_v33_full.training.zip`, đặt `RESTORE` và dùng đúng `MODE`.
""", markdown=True)
    add("""
from pathlib import Path
import csv, hashlib, json, sys

MODE = "pilot"         # Đổi thành "full" cho lượt chính
DATA_ROOT = None       # Tự tìm thư mục M5HisDoc có split_train.txt
SOURCE = None          # Tự tìm gói V3.2 full hay trọng số B/stage_2.pdparams
RESTORE = None         # Chỉ đặt khi chấm lại từ gói .training.zip V3.3
DEVICE = "gpu:0"
BATCH_SIZE = 4 if MODE == "pilot" else 16
STAGE_STEPS = 64 if MODE == "pilot" else 1350
LR = 5e-6
NEW_MULTIPLIER = 10

INPUT = Path("/kaggle/input")
ROOT = Path("/tmp/sn14_v33")
OUT = Path("/kaggle/working") / f"SN14_v33_{MODE}.zip"
if MODE not in ("pilot", "full") or not (3, 11) <= sys.version_info[:2] <= (3, 13):
    raise ValueError("Cần MODE hợp lệ và Python 3.11–3.13")
if DATA_ROOT is None:
    roots = [p.parent for p in INPUT.rglob("split_train.txt")
             if (p.parent / "M5HisDoc_regular/label_textline").is_dir()]
    if len(roots) != 1:
        raise ValueError(f"Đặt DATA_ROOT tới thư mục chứa split_train.txt. Tìm thấy {roots}")
    DATA_ROOT = roots[0]
DATA = Path(DATA_ROOT).expanduser().resolve()
for required in ("split_train.txt", "split_val.txt", "split_test.txt",
                 "M5HisDoc_regular/images", "M5HisDoc_regular/label_textline"):
    if not (DATA / required).exists():
        raise FileNotFoundError(DATA / required)

if RESTORE is None:
    if SOURCE is None:
        matches = [p for p in INPUT.rglob("SN14_v32_full.zip") if p.is_file()]
        if not matches:
            weights = list(INPUT.rglob("stage_2.pdparams"))
            matches = [p for p in weights if p.parent.name == "B"] or weights
        if len(matches) != 1:
            raise ValueError(f"Gắn V3.2 full hoặc đặt SOURCE tới B/stage_2.pdparams. Tìm thấy {matches}")
        SOURCE = matches[0]
    SOURCE = Path(SOURCE).resolve()
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    if (min(BATCH_SIZE, STAGE_STEPS) < 1 or not 0 < LR < 1 or not 1 <= NEW_MULTIPLIER <= 100
            or 2 * BATCH_SIZE * STAGE_STEPS > (738 if MODE == "pilot" else 85944)):
        raise ValueError("Kiểm tra batch, số bước, learning rate và hệ số lớp mới")
    config = [MODE, DEVICE, BATCH_SIZE, STAGE_STEPS, LR, NEW_MULTIPLIER]
    key = hashlib.sha256(json.dumps(config).encode()).hexdigest()[:12]
    WORK = ROOT / "runs" / MODE / key
    print("B2", SOURCE, "| mỗi nhánh", 2*STAGE_STEPS, "bước, batch", BATCH_SIZE)
else:
    RESTORE = Path(RESTORE).resolve()
    if not RESTORE.exists():
        raise FileNotFoundError(RESTORE)
    info = RESTORE.stat()
    key = hashlib.sha256(f"{RESTORE}|{info.st_size}|{info.st_mtime_ns}".encode()).hexdigest()[:12]
    WORK = ROOT / "restored" / MODE / key
    print("Khôi phục", RESTORE)
ROOT.mkdir(parents=True, exist_ok=True)
print(MODE, DATA, WORK, sep=" | ")
""")
    add("## 1. Môi trường GPU riêng và mã nguồn\n"
        "Dùng môi trường Paddle độc lập với PyTorch của Kaggle. Ô thu gọn chứa toàn bộ mã chạy.",
        markdown=True)
    payload = json.dumps({name: (CODE / name).read_text(encoding="utf-8") for name in source_files()},
                         ensure_ascii=False, sort_keys=True, indent=1)
    checksum = hashlib.sha256(payload.encode()).hexdigest()
    add(f"SOURCE_JSON = {payload!r}\nSOURCE_SHA256 = {checksum!r}\n" + """
if hashlib.sha256(SOURCE_JSON.encode()).hexdigest() != SOURCE_SHA256:
    raise ValueError("Mã nhúng đã thay đổi")
for name, code in json.loads(SOURCE_JSON).items():
    path = ROOT / "02_code" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") != code:
        raise ValueError(f"{path} khác mã nhúng. Hãy dùng phiên mới.")
    path.write_bytes(code.encode("utf-8"))
print("Mã V3.3", SOURCE_SHA256[:16])
""", hidden=True)
    setup, = [c.source for c in previous_notebook().cells
              if c.cell_type == "code" and c.source.startswith("import os\n") and "def run(" in c.source]
    add(setup)
    add("""
## 2. Xác minh B2 rồi tạo ảnh dòng

Đối chiếu SHA-256 trước khi nạp trọng số. Thống kê từ toàn bộ nhãn train, giữ đúng từ điển
và chỉ mục dòng của notebook 06 khi chạy full. Chữ hiếm thuộc nhóm 462 chữ mới có 10–99 lượt
trong các dòng train hợp lệ. Không lấy tần suất chữ từ validation hay test.
""", markdown=True)
    add("""
if RESTORE is None:
    run("v33_prepare.py", "--work-dir", WORK, "--data-root", DATA, "--source", SOURCE, "--mode", MODE)
else:
    run("v33_bundle.py", "--work-dir", WORK, "--restore", RESTORE, "--mode", MODE)
manifest = json.loads((WORK / "data/manifest.json").read_text("utf-8"))
print("Dòng train", manifest["train"]["kept"], "| số chữ hiếm", manifest["rare_classes"])

def train_branch(branch):
    if RESTORE is None:
        run("v33_train.py", "--work-dir", WORK, "--branch", branch, "--device", DEVICE,
            "--batch-size", BATCH_SIZE, "--stage-steps", STAGE_STEPS, "--lr", LR,
            "--new-multiplier", NEW_MULTIPLIER)
    report = json.loads((WORK / branch / "summary.json").read_text("utf-8"))
    stats = report["sampling"]
    print(branch, "lượt dòng hiếm", stats["sampled_rare_lines"], "/", stats["samples"],
          "| số lần lặp cao nhất", stats["max_repeats"])
    for h in report["history"]:
        rare = h["groups"].get("rare")
        print(f"{branch} · bước {h['steps']} · AR dòng cũ {h['dev_line_ar']:.3f}% · "
              f"AR dòng có chữ mới {h['novel_line_ar']:.3f}% · "
              f"recall chữ hiếm {rare['new_recall']:.2f}%" if rare else "Không có mẫu hiếm")
""")
    add("## 3. Nhánh U · lấy mẫu đều\nDùng Adam mới, giữ thống kê BatchNorm và lưu hai mốc.", markdown=True)
    add('train_branch("U")')
    add("""
## 4. Nhánh R · tăng số lần gặp chữ hiếm

Bắt đầu từ chính B2 với cùng số bước. Tăng tỷ lệ dòng chứa chữ hiếm lên 25%,
giới hạn mỗi dòng tối đa ba lượt. Gói dự phòng lưu cả hai nhánh để chấm tiếp nếu phiên bị ngắt.
""", markdown=True)
    add("""
train_branch("R")
if RESTORE is None:
    run("v33_bundle.py", "--work-dir", WORK, "--training-only", "--output", OUT.with_suffix(".training.zip"))
""")
    add("""
## 5. Đo AR toàn trang và chọn mốc để xác nhận

Mỗi trang chỉ phát hiện một lần. So sánh **b2** và **v33** sau cùng bước bỏ dấu `#` ASCII,
lưu riêng bản thô `b2_raw` và `v33_raw`. Nhãn, PP-OCRv6 gốc và V2 không bị lọc.

Full chọn bằng 800 trang đầu. Yêu cầu mức tăng từ 0,5 điểm so với B2 đã lọc, nhóm trang có
dưới 1% chữ mới giảm tối đa 0,2 điểm. R phải vượt U tốt nhất. Chỉ một mốc V3.3 đi tiếp
trên 200 trang cuối. Nếu không đạt điều kiện, vẫn ghi mốc tốt nhất để phân tích và giữ B2
làm phương án dự phòng. Pilot dùng 4 trang đầu và trang thứ 21 để kiểm tra quy trình.
""", markdown=True)
    add("""
run("v33_validate.py", "--work-dir", WORK, "--data-root", DATA, "--device", DEVICE)
result = WORK / "validation"
for name in ("dev_candidates.csv", "comparison.csv"):
    print(name)
    with (result / name).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            print(f"{row['split']:10} {row['method']:9} AR {row['ar_percent']}%  Δ B2 {row['delta_vs_b2_pp']} điểm")
meta = json.loads((result / "metadata.json").read_text("utf-8"))
print("Mốc V3.3 đã lưu", meta["selected"])
if MODE == "full":
    print("B2 khớp notebook 06", meta["matches_notebook_06"], "| đề xuất sơ bộ", meta["provisional"])
    if not meta["matches_notebook_06"]:
        print("Cần kiểm tra vì dự đoán B2 khác lần chạy notebook 06.")
else:
    print("Đã thử xong. Đặt MODE = 'full', RESTORE = None rồi Run All để lấy kết quả chính.")
""")
    add("## 6. Lưu kết quả\nTải ZIP cuối. Gói này đủ để đối chiếu các mốc và chuẩn bị chọn cấu hình test.",
        markdown=True)
    add("""
run("v33_bundle.py", "--work-dir", WORK, "--output", OUT)
print("Tải từ Output", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")
""")
    book = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    nb.validate(book)
    return book


if __name__ == "__main__":
    DEST.write_text(nb.writes(build_notebook())+"\n", encoding="utf-8", newline="\n")
    print(DEST)
