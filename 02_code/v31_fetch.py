"""Tải một lần và kiểm tra mã PaddleOCR cùng trọng số huấn luyện gốc của V3.1."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen


PROJECT = Path(__file__).resolve().parents[1]
PADDLE_ROOT = PROJECT / ".cache" / "PaddleOCR-v3.7.0"
WEIGHTS = PROJECT / ".cache" / "PP-OCRv6_medium_rec_pretrained.pdparams"
REPO_URL = "https://github.com/PaddlePaddle/PaddleOCR.git"
TAG = "v3.7.0"
REVISION = "b03f46425e8ff4442b268ce449e3eef758146cd4"
WEIGHTS_URL = (
    "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/"
    "PP-OCRv6_medium_rec_pretrained.pdparams"
)
WEIGHTS_SHA256 = "c4a110423c23739f157ff870e27f41649d8c89e4c8df5230c2cd2e9fd90a7e92"


def _git(*args):
    result = subprocess.run(
        ["git", "--no-optional-locks", *args],
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Không thể chạy Git.")
    return result.stdout.rstrip("\r\n")


def verify_repo(path):
    root = Path(path).resolve()
    if not root.is_dir() or not (root / ".git").exists():
        raise ValueError(f"{root} phải là thư mục gốc của bản sao Git PaddleOCR {TAG}.")
    revision = _git("-C", str(root), "rev-parse", "HEAD")
    if revision != REVISION:
        raise ValueError(f"{root} đang ở {revision}. Cần PaddleOCR {TAG} tại {REVISION}.")
    changes = _git("-C", str(root), "status", "--porcelain=v1", "--untracked-files=all")
    if changes:
        raise ValueError(f"Mã PaddleOCR tại {root} đã thay đổi. Hãy dùng bản sạch.\n{changes[:600]}")
    return revision


def verify_weights(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != WEIGHTS_SHA256:
        raise ValueError(f"Sai SHA-256 của {path}. Cần checkpoint huấn luyện {WEIGHTS.name}.")
    return digest.hexdigest()


def _clone(target):
    _git("clone", "--quiet", "--depth", "1", "--single-branch", "--branch", TAG,
         REPO_URL, str(target))


def _download(target):
    with urlopen(WEIGHTS_URL, timeout=120) as response, target.open("xb") as stream:
        shutil.copyfileobj(response, stream, length=1024 * 1024)


def _ensure(destination, fetch, verify):
    # Giữ nguyên bản đã có, kể cả khi bản đó không qua kiểm tra.
    if destination.exists() or destination.is_symlink():
        return verify(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Đang tải {destination.name}…", flush=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".v31-") as staging:
        candidate = Path(staging) / destination.name
        fetch(candidate)
        result = verify(candidate)
        if destination.exists() or destination.is_symlink():
            return verify(destination)
        candidate.rename(destination)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paddle-root", type=Path, default=PADDLE_ROOT)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    revision = _ensure(args.paddle_root, _clone, verify_repo)
    print(f"PaddleOCR {TAG} · {revision} · {args.paddle_root}", flush=True)
    digest = _ensure(args.weights, _download, verify_weights)
    print(f"PP-OCRv6_medium_rec · SHA-256 {digest} · {args.weights}", flush=True)


if __name__ == "__main__":
    main()
