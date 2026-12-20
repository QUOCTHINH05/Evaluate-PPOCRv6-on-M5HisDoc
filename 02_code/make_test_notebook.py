"""Đóng gói mã và cấu hình đã chốt vào notebook Kaggle test R. Không chạy OCR."""

from pathlib import Path

import nbformat as nb

HERE = Path(__file__).resolve().parent
DEST = HERE / "notebooks" / "04_kaggle_test.ipynb"


def build_notebook():
    files = [
        "prepare_data.py", "predict.py", "evaluate_ar.py", "reading_order.py",
        "layout_bands.py", "layout_columns.py", "check_freeze.py",
        "configs/ppocrv6.json", "configs/proposed.json", "configs/frozen.json",
        "notebooks/kaggle_gpu_setup.py",
    ]
    if (HERE / "layout_rank.py").is_file():
        files.append("layout_rank.py")
    # Giữ nguyên từng byte, kể cả kiểu xuống dòng, để đối chiếu SHA-256 khi chạy.
    sources = {name: (HERE / name).read_bytes().decode("utf-8") for name in files}
    cells = []

    def text(value):
        cells.append(nb.v4.new_markdown_cell(value.strip()))

    def code(value, *, hidden=False):
        cell = nb.v4.new_code_cell(value.strip())
        if hidden:
            cell.metadata["jupyter"] = {"source_hidden": True}
        cells.append(cell)

    text("""
# SN14 · Đánh giá chính thức trên 1.000 trang M5HisDoc-R

**Giao thức B · PP-OCRv6 Medium.** Notebook này dùng đúng mã và cấu hình đã chốt trên validation.
Giữ notebook và dữ liệu ở chế độ riêng tư. Chọn GPU T4 và bật Internet để tải gói và trọng số.
Gắn thư mục M5HisDoc đã giải nén, gồm ba tệp `split_*.txt`, `M5HisDoc_regular/images/`
và `M5HisDoc_regular/label_textline/`.

**Mặc định tắt test.** Chỉ khi nhóm đã sẵn sàng đánh giá chính thức, đặt `RUN_TEST = True`
rồi chạy từ đầu. Chương trình kiểm tra danh sách và sự hiện diện của ảnh, dự đoán hai bản trên
cùng một lượt OCR rồi mới đọc nhãn để chấm. Không chọn lại tham số theo kết quả test.
""")
    code("""
from pathlib import Path
import csv
import zipfile

RUN_TEST = False
DATA_ROOT = None  # Nếu có nhiều bộ dữ liệu, điền đường dẫn đến thư mục chứa split_test.txt
ROOT = Path("/kaggle/working/SN14_test")
DEVICE = "gpu:0"
verified = False

if RUN_TEST is True:
    if DATA_ROOT is None:
        roots = [p.parent for p in Path("/kaggle/input").rglob("split_test.txt")
                 if (p.parent / "M5HisDoc_regular/images").is_dir()]
        if len(roots) != 1:
            raise ValueError(f"Tìm thấy {roots}. Hãy đặt DATA_ROOT trong ô đầu.")
        DATA_ROOT = roots[0]
    DATA = Path(DATA_ROOT).expanduser().resolve()
    ROOT.mkdir(parents=True, exist_ok=True)
    print("Dữ liệu", DATA)
    print("Kết quả", ROOT)
else:
    print("Test đang tắt. Chưa đọc dữ liệu, cài thư viện hay chạy mô hình.")
""")
    text("""
## 1. Khôi phục mã nguồn và kiểm tra thiết bị

Các ô thu gọn chứa mã và cấu hình của dự án. Bộ cài tạo môi trường PaddleOCR riêng,
tách khỏi PyTorch của Kaggle. Chờ thông báo **SN14 GPU OK** trước khi tiếp tục.
""")
    code("""
def write_source(name, source):
    target = ROOT / "02_code" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.encode("utf-8"))
""")
    for name, source in sources.items():
        code(f"if RUN_TEST is True:\n    write_source({name!r}, {source!r})", hidden=True)
    code("""
if RUN_TEST is True:
    setup = ROOT / "02_code/notebooks/kaggle_gpu_setup.py"
    exec(compile(setup.read_bytes(), str(setup), "exec"), globals())
""")
    text("""
## 2. Kiểm tra dữ liệu và cấu hình

Chỉ kiểm tra các danh sách chính thức và đủ 1.000 đường dẫn ảnh test R.
Nếu kiểm tra cấu hình thất bại, dừng lại và xem log trong `SN14_test/logs/`.
""")
    code('''
if RUN_TEST is True:
    check_ids = """
import sys
from pathlib import Path
from prepare_data import read_splits, image_paths, id_text, PROJECT

root = Path(sys.argv[1])
ids = read_splits(root)["test"]
image_paths(root, ids)
folder = PROJECT / "01_data"
folder.mkdir(parents=True, exist_ok=True)
(folder / "test_ids.txt").write_bytes(id_text(ids).encode("utf-8"))
print("Đã kiểm tra", len(ids), "ảnh test R.")
"""
    run_logged("data-check", [PY, "-X", "utf8", "-c", check_ids, str(DATA)],
               cwd=ROOT / "02_code")
''')
    text("""
## 3. Dự đoán, chấm AR và kiểm tra lại

Nếu ngắt giữa chừng, giữ nguyên môi trường, mã và cache rồi chạy lại ô này.
Sau khi cả hai JSONL đã hoàn chỉnh, mã chấm kiểm tra ID và tính trung bình AR từng trang.
""")
    code("""
if RUN_TEST is True:
    verified = False
    freeze_cmd = [PY, "-X", "utf8", "-u", "02_code/check_freeze.py"]
    run_logged("freeze", [*freeze_cmd, "--check-models"])
    call("predict.py", "--split", "test", "--method", "both", "--device", DEVICE)
    call("evaluate_ar.py", "--split", "test")
    run_logged("verify-run", [*freeze_cmd, "--verify-run"])
    with (ROOT / "04_results/per_page.csv").open(encoding="utf-8-sig", newline="") as stream:
        pages = [row["page_id"] for row in csv.DictReader(stream)]
    ids = (ROOT / "01_data/test_ids.txt").read_text(encoding="utf-8").splitlines()
    if len(pages) != 1000 or len(set(pages)) != 1000 or set(pages) != set(ids):
        raise ValueError("Bảng AR theo trang không khớp đủ 1.000 ID test R.")
    with (ROOT / "04_results/comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            print(" | ".join(row))
    verified = True
""")
    text("""
## 4. Lưu tệp kết quả

Tải `SN14_test_results.zip` trong Output. Tệp chứa ID, mã và cấu hình, hai JSONL, metadata,
bảng AR và điểm từng trang. Ảnh, nhãn, tệp ví dụ chứa nhãn, cache, log và trọng số không được đưa vào ZIP.
Đối chiếu bảng trước khi ghép với README và báo cáo chính thức.
""")
    code(f"""
if RUN_TEST is True:
    if not verified:
        raise RuntimeError("Chưa xác minh kết quả ở mục 3.")
    files = ["02_code/" + name for name in {files!r}]
    files += [
        "01_data/test_ids.txt",
        "03_predictions/ppocrv6_baseline.jsonl", "03_predictions/ppocrv6_baseline.meta.json",
        "03_predictions/proposed_method.jsonl", "03_predictions/proposed_method.meta.json",
        "04_results/comparison.csv", "04_results/per_page.csv",
    ]
    archive = ROOT.parent / "SN14_test_results.zip"
    temp = archive.with_suffix(".zip.part")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name in files:
            bundle.write(ROOT / name, name)
    with zipfile.ZipFile(temp) as bundle:
        if bundle.testzip() is not None or set(bundle.namelist()) != set(files):
            raise ValueError("ZIP chưa đầy đủ hoặc không đọc được.")
    temp.replace(archive)
    print(archive, round(archive.stat().st_size / 1024**2, 2), "MiB")
""")
    book = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    })
    nb.validate(book)
    for cell in book.cells:
        if cell.cell_type == "code":
            compile(cell.source, str(DEST), "exec")
    return book


if __name__ == "__main__":
    notebook = build_notebook()
    nb.write(notebook, DEST)
    print(DEST, len(notebook.cells), "ô")
