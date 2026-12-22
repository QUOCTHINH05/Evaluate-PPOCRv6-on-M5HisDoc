"""Tạo notebook 06 dùng độc lập với M5HisDoc-R và checkpoint V3.1 trên Kaggle."""
import hashlib
import json

import nbformat as nb

from check_freeze import CODE, verify_code
from v32_bundle import source_files

DEST = CODE / "notebooks/06_kaggle_v32.ipynb"


def build_notebook():
    verify_code()
    cells = []

    def add(content, markdown=False, hidden=False):
        make = nb.v4.new_markdown_cell if markdown else nb.v4.new_code_cell
        cell = make(content.strip(), id=f"v32-{len(cells):02d}")
        if hidden:
            cell.metadata["jupyter"] = {"source_hidden": True}
        if not markdown:
            compile(cell.source, str(DEST), "exec")
        cells.append(cell)

    add("""
# SN14 · V3.2 · Mở rộng từ điển PP-OCRv6 trên M5HisDoc-R

**Giao thức B · Một GPU T4 · Chỉ chấm validation.** A tiếp tục V3.1 với 18.708 chữ.
B dùng 19.170 chữ và bổ sung các dòng đủ điều kiện. Hai nhánh bắt đầu từ cùng epoch 2.

1. Bật **Internet**, chọn **GPU T4**, gắn dataset M5HisDoc đã giải nén như notebook 05.
2. Gắn thêm **một** nguồn riêng tư chứa `epoch_02.pdparams` của V3.1 đạt AR 74,355080%.
   Có thể dùng output của notebook 05 còn `SN14_v31_full.zip`, thư mục giải nén hoặc riêng tệp trọng số.
   Không cần tải mã nguồn lên Kaggle. Tệp `inference.pdiparams` chỉ dùng suy luận.
3. Chạy **Run All** ở chế độ `pilot`. Sau khi kiểm tra đủ hai nhánh và ZIP, đổi `MODE` thành
   `"full"` và chạy lại từ đầu. Hai chế độ ghi vào thư mục riêng.
4. Tải **SN14_v32_full.zip** và giữ riêng tư. Xem hàng `val / v32` trong `validation/comparison.csv`.

Trong cùng phiên, chạy lại ô bị ngắt để tiếp tục từ mốc huấn luyện hoặc trang gần nhất đã ghi.
Nếu đã tải gói `.training.zip`, có thể gắn lại gói đó trong phiên khác và đặt `RESTORE`
để chấm tiếp. Chỉ khôi phục gói do bạn tạo bằng chính notebook này.
""", markdown=True)
    add("""
from pathlib import Path
import csv, hashlib, json, sys

MODE = "pilot"       # "pilot" hoặc "full"
DATA_ROOT = None     # Thư mục chứa split_train.txt nếu có nhiều bản M5HisDoc
SOURCE = None        # Tự dò epoch_02.pdparams hoặc SN14_v31_full.zip dưới /kaggle/input
RESTORE = None       # ZIP .training.zip của V3.2 hoặc thư mục đã giải nén, bỏ qua huấn luyện
DEVICE = "gpu:0"
BATCH_SIZE = 4 if MODE == "pilot" else 16
STAGE_STEPS = 64 if MODE == "pilot" else 2700
LR = 1e-5
NEW_MULTIPLIER = 10

INPUT = Path("/kaggle/input")
ROOT = Path("/tmp/sn14_v32")
OUT = Path("/kaggle/working") / f"SN14_v32_{MODE}.zip"
if MODE not in ("pilot", "full") or not (3, 11) <= sys.version_info[:2] <= (3, 13):
    raise ValueError("Cần MODE hợp lệ và Python 3.11–3.13")
if min(BATCH_SIZE, STAGE_STEPS) < 1 or not 0 < LR < 1 or not 1 <= NEW_MULTIPLIER <= 100:
    raise ValueError("Kiểm tra batch, số bước, LR và hệ số lớp mới")
if DATA_ROOT is None:
    roots = [p.parent for p in INPUT.rglob("split_train.txt")
             if (p.parent / "M5HisDoc_regular/label_textline").is_dir()]
    if len(roots) != 1:
        raise ValueError(f"Đặt DATA_ROOT tới đúng M5HisDoc. Tìm thấy {roots}")
    DATA_ROOT = roots[0]
DATA = Path(DATA_ROOT).expanduser().resolve()
for required in ("split_train.txt", "split_val.txt", "split_test.txt",
                 "M5HisDoc_regular/images", "M5HisDoc_regular/label_textline"):
    if not (DATA / required).exists():
        raise FileNotFoundError(DATA / required)
if RESTORE is None:
    if SOURCE is None:
        matches = list(INPUT.rglob("epoch_02.pdparams")) or list(INPUT.rglob("SN14_v31_full.zip"))
        if len(matches) != 1:
            raise ValueError(f"Gắn checkpoint V3.1, đặt SOURCE nếu cần. Tìm thấy {matches}")
        SOURCE = matches[0]
    SOURCE = Path(SOURCE).resolve()
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    config = [MODE, DEVICE, BATCH_SIZE, STAGE_STEPS, LR, NEW_MULTIPLIER]
    key = hashlib.sha256(json.dumps(config).encode()).hexdigest()[:12]
    WORK = ROOT / "runs" / MODE / key
    print("Checkpoint", SOURCE, "| mỗi nhánh", 2*STAGE_STEPS, "bước, batch", BATCH_SIZE)
else:
    RESTORE = Path(RESTORE).resolve()
    if not RESTORE.exists():
        raise FileNotFoundError(RESTORE)
    key = hashlib.sha256(str(RESTORE).encode()).hexdigest()[:12]
    WORK = ROOT / "restored" / MODE / key
    print("Khôi phục", RESTORE)
ROOT.mkdir(parents=True, exist_ok=True)
print(MODE, DATA, WORK, sep=" | ")
""")
    add("## 1. Mã nguồn và môi trường GPU riêng\n"
        "Ô thu gọn chứa mã nguồn. Môi trường Paddle tách khỏi PyTorch của Kaggle.", markdown=True)
    sources = {name: (CODE / name).read_text(encoding="utf-8") for name in source_files()}
    payload = json.dumps(sources, ensure_ascii=False, sort_keys=True, indent=1)
    checksum = hashlib.sha256(payload.encode()).hexdigest()
    add(f"SOURCE_JSON = {payload!r}\nSOURCE_SHA256 = {checksum!r}\n" + """
if hashlib.sha256(SOURCE_JSON.encode()).hexdigest() != SOURCE_SHA256:
    raise ValueError("Mã nhúng bị thay đổi")
for name, code in json.loads(SOURCE_JSON).items():
    path = ROOT / "02_code" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") != code:
        raise ValueError(f"{path} khác bản nhúng. Hãy mở phiên Kaggle mới.")
    path.write_bytes(code.encode("utf-8"))
print("Mã V3.2", SOURCE_SHA256[:16])
""", hidden=True)
    setup = sources["notebooks/kaggle_gpu_setup.py"]
    setup = setup[setup.index("import os"):setup.index("def call(")]
    add(setup + """
run_logged("recognition-deps", [*pip_cmd, "scikit-image==0.25.2", "scipy>=1.14,<2",
                               "PyYAML>=6,<7", "opencv-contrib-python==4.10.0.84",
                               "numpy==2.3.5", "Pillow==12.1.0"])

def run(script, *args):
    run_logged(Path(script).stem, [PY, "-B", "-X", "utf8", "-u",
               str(ROOT / "02_code" / script), *map(str, args)])

run("check_freeze.py", "--check-models")
""")
    add("""
## 2. Từ điển và ảnh dòng

Tính 462 chữ mới từ nhãn của 2.000 trang **train** ở cả hai chế độ. Mỗi chữ phải còn ít nhất 10 lượt
trong các dòng sử dụng được. Pilot chỉ cắt ảnh của 30 trang train và 20 trang dev.
Chế độ full dùng 800 trang dev đầu, giữ lại 200 trang cuối để kiểm tra.
""", markdown=True)
    add("""
if RESTORE is None:
    run("v32_prepare.py", "--work-dir", WORK, "--data-root", DATA, "--source", SOURCE, "--mode", MODE)
else:
    run("v32_bundle.py", "--work-dir", WORK, "--restore", RESTORE, "--mode", MODE)
manifest = json.loads((WORK / "data/manifest.json").read_text("utf-8"))
print("Dòng train A / B", manifest["control_lines"], "/", manifest["train"]["kept"])
print("Dòng dev theo từ điển cũ", manifest["val"]["kept"])

def train_branch(branch):
    if RESTORE is None:
        run("v32_train.py", "--work-dir", WORK, "--branch", branch, "--device", DEVICE,
            "--batch-size", BATCH_SIZE, "--stage-steps", STAGE_STEPS,
            "--lr", LR, "--new-multiplier", NEW_MULTIPLIER)
    summary = json.loads((WORK / branch / "summary.json").read_text("utf-8"))
    for row in summary["history"]:
        print(f"{branch} · bước {row['steps']} · AR dòng cũ {row['dev_line_ar']:.3f}% · "
              f"AR dòng chứa chữ mới {row['novel_line_ar']:.3f}% · "
              f"chữ mới đúng {row['new_correct']}/{row['new_chars']}")
""")
    add("## 3. Đối chứng A · tiếp tục V3.1\nGiữ từ điển cũ và cùng ngân sách cập nhật với B.", markdown=True)
    add('train_branch("A")')
    add("""
## 4. V3.2 B · mở rộng CTC và NRTR

Khởi tạo từ các cặp nhầm trên **train**. Áp dụng hệ số cập nhật riêng cho lớp mới.
Hai mốc được lưu cùng thông tin AR dòng. Việc chọn mốc dựa trên AR toàn trang ở bước 5.
Tải ZIP dự phòng nếu muốn tách huấn luyện và chấm sang hai phiên.
""", markdown=True)
    add("""
train_branch("B")
if RESTORE is None:
    run("v32_bundle.py", "--work-dir", WORK, "--training-only", "--output", OUT.with_suffix(".training.zip"))
""")
    add("""
## 5. Chọn trên dev rồi kiểm tra toàn trang

Chọn riêng mốc tốt nhất của A và B trên cùng vùng phát hiện. Sau khi khóa mốc, chỉ B được so với
V3.1, V2 và bản gốc trên các trang giữ lại. Pilot dùng 4 trang đầu và trang thứ 21 để thử quy trình.
Trong bảng cuối, cột better/equal/worse so với V3.1. Không điều chỉnh tham số theo điểm 200 trang cuối.
""", markdown=True)
    add("""
run("v32_validate.py", "--work-dir", WORK, "--data-root", DATA, "--device", DEVICE)
result = WORK / "validation"
for filename in ["dev_candidates.csv", "comparison.csv"]:
    print(filename)
    with (result / filename).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            print(f"{row['split']:10} {row['method']:7} AR {row['ar_percent']}%  "
                  f"Δ V3.1 {row['delta_vs_v31_pp']} điểm  Δ V2 {row['delta_vs_v2_pp']} điểm")
meta = json.loads((result / "metadata.json").read_text("utf-8"))
print("Mốc B được lưu", meta["selected"])
if MODE == "full":
    print("Đề xuất theo tiêu chí dev và kiểm tra", meta["recommendation"])
else:
    print("Chỉ kiểm tra quy trình. Đặt MODE = 'full' và RESTORE = None để chạy đầy đủ.")
""")
    add("## 6. Lưu kết quả\nZIP cuối chứa checkpoint và bản xuất B được chọn, từ điển, mã, dự đoán và bảng điểm.",
        markdown=True)
    add("""
run("v32_bundle.py", "--work-dir", WORK, "--output", OUT)
print("Tải từ Output", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")
""")
    book = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    nb.validate(book)
    return book


if __name__ == "__main__":
    DEST.write_text(nb.writes(build_notebook())+"\n", encoding="utf-8", newline="\n")
    print(DEST)
