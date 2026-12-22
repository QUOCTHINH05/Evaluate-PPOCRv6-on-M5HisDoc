"""Tạo notebook Kaggle 08 và gói trọng số R2 tối giản, không kèm bất kỳ dự đoán nào."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import nbformat as nb

from check_freeze import CODE, FILES, verify_code
from final_predict import check_export
from kaggle_evidence import MODEL

DEST = CODE / "notebooks/08_kaggle_test_final.ipynb"
SOURCES = (*FILES, "configs/frozen.json", "configs/r2.json", "v31_validate.py",
           "final_predict.py", "final_score.py", "kaggle_evidence.py")


def model_archive(path):
    lock = check_export(MODEL)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in lock["export"]["files"]:
            z.write(MODEL / name, "R/export_2/" + name)


def build_notebook():
    verify_code()
    cells = []

    def add(source, *, md=False, hidden=False):
        make = nb.v4.new_markdown_cell if md else nb.v4.new_code_cell
        cell = make(source.strip(), id=f"sn14-08-{len(cells):02d}")
        if hidden:
            cell.metadata["jupyter"] = {"source_hidden": True}
        if not md:
            compile(cell.source, str(DEST), "exec")
        cells.append(cell)

    add("""
# SN14 · Test toàn trang trên M5HisDoc-R
**Giao thức B · 1.000 trang · PP-OCRv6 Medium gốc / V2 / V3.3 R2**

1. Trên Kaggle, chọn **GPU T4**, bật **Internet**, giữ phiên và dữ liệu riêng tư.
2. Gắn **M5HisDoc đã giải nén**, đủ ba tệp `split_*.txt`, ảnh test R và nhãn `label_textline`.
3. Gắn **một** nguồn R2. Dùng output notebook 07 chứa `SN14_v33_full.zip`, thư mục `R/export_2`
   hoặc gói riêng `SN14_R2_inference.zip`. Chỉ ba tệp `inference.*` đúng mã băm được nạp.
4. Chọn **Save Version → Save & Run All** để lưu minh chứng. Mặc định chạy đủ 1.000 trang trên GPU 0.
   Kiểm tra bảng ở mục 5 và tải ZIP trong Output. Gửi lại ZIP và đường dẫn phiên Kaggle nếu có.

Không cần GitHub, tập train, ảnh validation hay bản chép đã có. Mỗi lần chạy từ đầu tạo thư mục mới.
Nếu mất kết nối trong lúc suy luận nhưng kernel còn hoạt động, chạy lại **từ mục 3** để dùng lại các trang
đã hoàn tất trong chính phiên này. Khi kernel đã bị hủy, chọn Run All để chạy mới.
""", md=True)
    add("""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, subprocess, sys, tempfile, time

DATA_ROOT = None  # Hoặc "/kaggle/input/.../M5HisDoc" chứa split_test.txt
R2_SOURCE = None  # Hoặc đường dẫn file ZIP hay thư mục R/export_2
DEVICE = "gpu:0"
INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
if not (3, 11) <= sys.version_info[:2] <= (3, 13):
    raise RuntimeError("Môi trường của notebook 07 cần Python 3.11–3.13")
ROOT = Path(tempfile.mkdtemp(prefix="sn14-08-"))
OUT = OUTPUT / "SN14_test_08.zip"
if OUT.exists():
    OUT = OUTPUT / f"SN14_test_08_{ROOT.name}.zip"
print("Phiên", ROOT.name, "| bắt đầu UTC", datetime.now(timezone.utc).isoformat())
print("Python", sys.version.split()[0], "| thiết bị", DEVICE)
""")

    add("""
## 1. Kiểm tra đầu vào và cấu hình đã khóa
Ô thu gọn khôi phục mã nguồn và xác minh SHA-256. Đối chiếu các danh sách ID, sự hiện diện của
1.000 ảnh test và mô hình R2 đã chọn trên validation. Chưa mở nội dung nhãn test.
""", md=True)
    payload = json.dumps({p: (CODE / p).read_text(encoding="utf-8") for p in SOURCES},
                         ensure_ascii=False, sort_keys=True)
    add(f"SOURCE_JSON = {payload!r}\nSOURCE_SHA256 = {hashlib.sha256(payload.encode()).hexdigest()!r}\n" + """
if hashlib.sha256(SOURCE_JSON.encode()).hexdigest() != SOURCE_SHA256:
    raise ValueError("Mã nguồn nhúng đã thay đổi")
sources = {}
for name, source in json.loads(SOURCE_JSON).items():
    target = ROOT / "02_code" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.encode("utf-8"))
    sources[name] = hashlib.sha256(target.read_bytes()).hexdigest()
(ROOT / "sources.json").write_text(json.dumps(sources), encoding="utf-8")
print("SHA-256 mã nhúng", SOURCE_SHA256)
""", hidden=True)
    add("""
check = [sys.executable, "-B", "-X", "utf8", "-u", "02_code/kaggle_evidence.py",
         "prepare", "--inputs", str(INPUT)]
if DATA_ROOT is not None:
    check.extend(["--data-root", str(DATA_ROOT)])
if R2_SOURCE is not None:
    check.extend(["--source", str(R2_SOURCE)])
result = subprocess.run(check, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        encoding="utf-8", errors="replace")
print(result.stdout)
if result.returncode:
    raise RuntimeError("Kiểm tra DATA_ROOT và R2_SOURCE theo lỗi phía trên.")
DATA = Path(json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))["data"])
""")
    add("""
## 2. Xác minh GPU và PP-OCRv6 Medium
Dùng môi trường Paddle riêng của notebook 07 để tránh xung đột PyTorch/NCCL.
Cần thấy **SN14 GPU OK**, tên GPU và xác nhận cấu hình gốc trước khi suy luận.
""", md=True)
    previous = nb.read(CODE / "notebooks/07_kaggle_v33.ipynb", as_version=4)
    setup, = [cell.source for cell in previous.cells if cell.cell_type == "code"
              and cell.source.startswith("import os\n") and "def run(" in cell.source]
    add(setup + '\nrun_logged("gpu-info", ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", '
        '"--format=csv"])')

    add("""
## 3. Dự đoán ba bản chép cho từng ảnh
Detector chỉ chạy một lần cho mỗi trang. Bản gốc dùng thứ tự PaddleOCR, V2 sắp xếp lại đúng các
vùng đó. R2 nhận dạng lại cùng vùng, dùng thứ tự V2 rồi bỏ dấu `#` ASCII khỏi riêng đầu ra R2.
Bước này chỉ cần ảnh và danh sách ID. Các trang rỗng vẫn có mặt trong cả ba JSONL.
""", md=True)
    add("""
def utc():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

timing = ROOT / "04_results/timing.json"
if timing.exists():
    raise RuntimeError("Phiên này đã dự đoán đủ. Chạy tiếp mục 4 hoặc Run All để tạo phiên mới.")
attempt = len(list(LOGS.glob("predict-*.log"))) + 1
cached = len(list((ROOT / "cache").glob("*/*.json")))
start_utc = utc()
start = time.perf_counter()
print("Bắt đầu UTC", start_utc, "| lần chạy", attempt, "| trang có sẵn trong phiên", cached)
run_logged(f"predict-{attempt:02d}", [
    PY, "-B", "-X", "utf8", "-u", "02_code/final_predict.py", "--data-root", str(DATA),
    "--device", DEVICE, "--split", "test", "--output", str(ROOT)])
elapsed = time.perf_counter() - start
pred_dir = ROOT / "03_predictions"
files = {"baseline": "ppocrv6_baseline.jsonl", "proposed": "proposed_method.jsonl", "r2": "v33_r2.jsonl"}
hashes = {key: sha(pred_dir / name) for key, name in files.items()}
if len(list((ROOT / "cache").glob("*/*.json"))) != 1000:
    raise RuntimeError("Chưa có đúng 1.000 trang dự đoán trong phiên này")
record = dict(run_id=ROOT.name, source_sha256=SOURCE_SHA256, prediction_started_utc=start_utc,
              prediction_finished_utc=utc(), attempt=attempt, cached_before_attempt=cached,
              last_attempt_seconds=round(elapsed, 3), predictions_sha256=hashes)
timing.parent.mkdir(exist_ok=True)
timing.write_text(json.dumps(record, indent=2), encoding="utf-8")
print("Kết thúc UTC", record["prediction_finished_utc"], "| thời gian lượt này", round(elapsed, 1), "giây")
for key, name in files.items():
    print(name, hashes[key])
""")

    add("""
## 4. Chấm và xác minh lần hai
Bộ chấm kiểm tra ID và nguồn gốc của ba JSONL trước khi đọc nhãn.
Bỏ khoảng trắng và xuống dòng ở cả hai chuỗi. Tính AR theo ký tự trên mỗi trang rồi lấy trung bình
trên 1.000 trang, kể cả trang rỗng và điểm âm. Sau đó đọc lại từng JSONL, chấm lại từ nhãn và
đối chiếu từng ô của cả hai CSV. ZIP chỉ được xuất sau khi toàn bộ kiểm tra thành công.
""", md=True)
    add("""
verified = False
if not (ROOT / "04_results/timing.json").is_file():
    raise RuntimeError("Hãy hoàn tất mục 3 trước khi chấm.")
run("final_score.py", "--data-root", DATA, "--split", "test", "--run-dir", ROOT, "--write")
run("kaggle_evidence.py", "finish", "--data-root", DATA, "--output", OUT)
verified = True
""")
    add("""
## 5. Kết quả và minh chứng
**S / D / I** lần lượt là số phép thay, bỏ sót và chèn trên toàn tập. Chênh lệch AR được tính trước
khi làm tròn. ZIP gồm cấu hình, mã chạy, danh sách ID, ba JSONL và metadata, điểm từng trang,
bảng so sánh, thời gian chạy, log GPU và OCR, cùng mã băm để đối chiếu. Không kèm ảnh, nhãn,
trọng số, cache hay thông tin đăng nhập. Giữ riêng tư vì ZIP chứa văn bản dự đoán.
""", md=True)
    add(r"""
from IPython.display import display, Markdown
import zipfile
if not verified or not OUT.is_file():
    raise RuntimeError("Chưa có ZIP đã kiểm tra ở mục 4.")
with zipfile.ZipFile(OUT) as archive:
    info = json.loads(archive.read("04_results/summary.json"))
if info["run_id"] != ROOT.name:
    raise RuntimeError("ZIP thuộc lượt chạy khác")
print("SN14 · M5HisDoc-R · Test B ·", info["run_id"], "| UTC", info["verified_utc"])
print(info["gpu"])
rows = ["| Phương pháp | Trang | AR (%) | Rỗng | S | D | I |", "|---|---:|---:|---:|---:|---:|---:|"]
for row in info["scores"].values():
    rows.append("| {method} | {pages} | **{ar_percent:.6f}** | {empty} | {s} | {d} | {i} |".format(**row))
display(Markdown("\n".join(rows)))
pairs = ["| So sánh | Δ AR (điểm %) | Tăng | Bằng | Giảm |", "|---|---:|---:|---:|---:|"]
for key, name in [("proposed_vs_baseline", "V2 so với gốc"), ("r2_vs_proposed", "R2 so với V2"),
                  ("r2_vs_baseline", "R2 so với gốc")]:
    pairs.append(("| " + name + " | {delta_pp:+.6f} | {better} | {equal} | {worse} |").format(
        **info["differences"][key]))
display(Markdown("\n".join(pairs)))
print("SHA-256 nhóm ảnh", info["input_sha256"])
print("SHA-256 ZIP", sha(OUT))
print("Tải tệp trong Output", OUT, f"({OUT.stat().st_size/1e6:.2f} MB)")
""")
    book = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    nb.validate(book)
    return book


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-zip", type=Path, help="Gói R2 dùng riêng nếu không gắn output 07")
    args = parser.parse_args()
    DEST.write_text(nb.writes(build_notebook())+"\n", encoding="utf-8", newline="\n")
    print(DEST)
    if args.model_zip:
        model_archive(args.model_zip)
        print(args.model_zip)
