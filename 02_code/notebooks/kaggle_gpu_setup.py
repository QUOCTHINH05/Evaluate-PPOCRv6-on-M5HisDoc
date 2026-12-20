"""Kaggle SN14 • Chép cả ô này sau mục 3 của notebook cũ, sau đó chạy lại mục 4."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# ROOT, DATA và DEVICE được khai báo ở mục 1. Chỉ đổi Python của tiến trình OCR.
assert (3, 10) <= sys.version_info[:2] <= (3, 13), "Cần Python 3.10–3.13"
if "OCR_VENV" not in globals():
    OCR_VENV = Path(tempfile.mkdtemp(prefix="sn14-paddle-"))

OCR_ENV = os.environ.copy()
for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "PIP_TARGET", "PIP_PREFIX", "PIP_USER"):
    OCR_ENV.pop(key, None)
OCR_ENV.update(PYTHONNOUSERSITE="1", PADDLE_PDX_CACHE_HOME=str(ROOT / ".cache/paddlex"),
               PADDLE_PDX_MODEL_SOURCE="BOS", PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True")
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)


def run_logged(name, command, cwd=ROOT):
    """Hiện cả stdout lẫn stderr và lưu log ngoài tệp ZIP kết quả."""
    log = LOGS / (name + ".log")
    print(f"[{name}] {log}", flush=True)
    with log.open("w", encoding="utf-8") as out:
        with subprocess.Popen(command, cwd=cwd, env=OCR_ENV, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace", bufsize=1) as proc:
            try:
                for line in proc.stdout:
                    out.write(line)
                    out.flush()
                    print(line, end="", flush=True)
                code = proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
                raise
    if code:
        raise RuntimeError(f"{name} dừng với mã {code}. Xem lỗi gốc ở trên hoặc trong {log}.")


PY = str(OCR_VENV / "bin/python")
if not Path(PY).is_file():
    run_logged("venv", [sys.executable, "-m", "venv", "--without-pip", str(OCR_VENV)])
print("Python dành cho OCR", PY)
pip_cmd = [sys.executable, "-m", "pip", "--python", PY, "install",
           "--disable-pip-version-check", "--progress-bar", "off"]
run_logged("paddle-gpu", [*pip_cmd, "paddlepaddle-gpu==3.2.2",
                         "-i", "https://www.paddlepaddle.org.cn/packages/stable/cu126/"])
run_logged("ocr-packages", [*pip_cmd, "paddleocr==3.7.0", "paddlex[ocr-core]==3.7.2",
                            "rapidfuzz==3.14.3", "numpy==2.3.5", "Pillow==12.1.0", "wrapt"])

# Ưu tiên thư viện NVIDIA của chính môi trường Paddle trong tiến trình con.
cuda_dirs = sorted(OCR_VENV.glob("lib/python*/site-packages/nvidia/*/lib"))
OCR_ENV["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [
    *map(str, cuda_dirs), OCR_ENV.get("LD_LIBRARY_PATH", "")]))
probe = """
import importlib.util, sys
from importlib.metadata import version
assert sys.prefix != sys.base_prefix, "Chưa dùng Python riêng"
assert importlib.util.find_spec("torch") is None, "PyTorch vẫn có mặt trong môi trường OCR"
from paddlex.inference.utils.official_models import official_models
from paddleocr import PaddleOCR
import paddle
assert paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() >= 1, "Kiểm tra GPU"
paddle.set_device(sys.argv[1])
print("PaddleX", version("paddlex"), "| PaddleOCR", version("paddleocr"))
print("Paddle", paddle.__version__, paddle.device.get_device(), paddle.ones([1]).numpy())
print("SN14 GPU OK")
"""
run_logged("gpu-check", [PY, "-X", "utf8", "-u", "-c", probe, DEVICE])


def call(script, *args):
    run_logged(Path(script).stem,
               [PY, "-X", "utf8", "-u", "02_code/" + script, "--data-root", str(DATA), *args])
