"""Fine-tune PP-OCRv6 Medium Recognition, chọn checkpoint bằng AR dòng trên dev và xuất CTC."""
import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from evaluate_ar import normalize
from predict import read_json, write_json
from rapidfuzz.distance import Levenshtein
from v31_fetch import PADDLE_ROOT, WEIGHTS, verify_repo, verify_weights


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_index(data, split, info, dictionary, max_chars):
    from v31_prepare import label_error
    path = data / (split + ".txt")
    if file_hash(path) != info["list_sha256"]:
        raise ValueError(f"Chỉ mục {split} khác manifest")
    records = []
    crops = hashlib.sha256()
    for row in path.read_text(encoding="utf-8").splitlines():
        relative, label = row.split("\t")
        parts = Path(relative).parts
        if (len(parts) != 3 or parts[0] != split or ".." in parts
                or label_error(label, dictionary, max_chars)):
            raise ValueError(f"Mẫu {split} không hợp lệ trong {relative}")
        path = data / relative
        crops.update(hashlib.sha256(path.read_bytes()).digest())
        records.append((path, label))
    if crops.hexdigest() != info["crops_sha256"]:
        raise ValueError(f"Ảnh đã cắt cho {split} khác manifest")
    if not records or len(records) != info["kept"]:
        raise ValueError(f"Sai số dòng trong {split}")
    return records


def encode(text, codes):
    """ID CTC bắt đầu từ 1. NRTR dành 0,1,2,3 cho padding, unknown, start, end."""
    if not 1 <= len(text) <= 23:
        raise ValueError("NRTR cần 1–23 ký tự và 2 token biên")
    ctc = [codes[c] for c in text]
    nrtr = [2] + [x+3 for x in ctc] + [3]
    return ctc + [0]*(25-len(ctc)), nrtr + [0]*(25-len(nrtr))


def decode(indices, alphabet):
    return normalize("".join(alphabet[i-1] for j, i in enumerate(indices)
                             if i and (j == 0 or i != indices[j-1])))


def input_array(path):
    """RecResizeImg của PaddleOCR, BGR, giữ tỷ lệ trong khung 48 × 320 rồi đệm phải."""
    import cv2
    import numpy as np
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Không thể đọc {path}")
    h, w = image.shape[:2]
    width = min(320, math.ceil(48*w/h))
    resized = cv2.resize(image, (width, 48)).astype(np.float32)
    array = np.zeros((3, 48, 320), dtype=np.float32)
    array[:, :, :width] = (resized.transpose(2, 0, 1)/255 - 0.5)/0.5
    return array


def batches(rows, batch_size, seed=None):
    import numpy as np
    import paddle
    order = list(range(len(rows)))
    if seed is not None:
        random.Random(seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        group = [rows[i] for i in order[start:start+batch_size]]
        images = np.stack([input_array(p) for p, _ in group])
        yield paddle.to_tensor(images), [label for _, label in group]


def score_lines(model, records, batch_size, alphabet):
    import paddle
    model.eval()
    scores = []
    with paddle.no_grad():
        for x, labels in batches(records, batch_size):
            predictions = model(x).argmax(-1).numpy().tolist()
            for truth, ids in zip(labels, predictions, strict=True):
                text = decode(ids, alphabet)
                scores.append(100 * (1 - Levenshtein.distance(truth, text) / len(truth)))
    return fmean(scores)


def train_epoch(model, records, args, epoch, codes, loss_fn, optimizer):
    import paddle
    model.train()
    # Lô nhỏ, nhiều dòng cùng một trang. Dùng thống kê BN gốc, vẫn học hệ số và độ lệch.
    if not args.update_bn:
        for layer in model.sublayers():
            if isinstance(layer, (paddle.nn.BatchNorm1D, paddle.nn.BatchNorm2D, paddle.nn.BatchNorm3D)):
                layer.eval()
    paddle.seed(args.seed + epoch)
    steps = math.ceil(len(records)/args.batch_size)
    started = time.perf_counter()
    losses = []
    for i, (x, labels) in enumerate(batches(records, args.batch_size, args.seed+epoch), 1):
        ctc, nrtr = zip(*(encode(text, codes) for text in labels))
        target = [paddle.to_tensor(seq, dtype="int64") for seq in
                  (list(ctc), list(nrtr), [len(t) for t in labels])]
        prediction = model(x, data=target)
        loss = loss_fn(prediction, [x, *target])["loss"]
        value = float(loss.item())
        if not math.isfinite(value):
            raise FloatingPointError(f"Loss không hữu hạn tại epoch {epoch}, bước {i}")
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()
        losses.append(value)
        if i == 1 or i % 100 == 0 or i == steps:
            secs = time.perf_counter()-started
            print(f"epoch {epoch}/{args.epochs} | {i}/{steps} | loss {fmean(losses[-100:]):.4f}"
                  f" | {secs/i:.3f} giây/bước", flush=True)
    return fmean(losses)


def strict_load(model, params):
    expected = model.state_dict()
    if params.keys() != expected.keys():
        raise ValueError("Checkpoint khác kiến trúc PP-OCRv6_medium_rec")
    for name, value in expected.items():
        if tuple(params[name].shape) != tuple(value.shape):
            raise ValueError(f"Sai kích thước trọng số {name}")
    model.set_state_dict(params)


def save_state(state, path):
    import paddle
    temp = path.with_suffix(path.suffix + ".part")
    paddle.save(state, str(temp))
    temp.replace(path)


def export_rec(model, config, out, alphabet, best_hash):
    import yaml
    from ppocr.utils.export_model import export
    files = ["inference.json", "inference.yml", "inference.pdiparams"]
    if out.exists():
        info = read_json(out / "source.json")
        if (info["best_sha256"] != best_hash or
                any(info["files"][f] != file_hash(out / f) for f in files)):
            raise ValueError(f"{out} chứa một bản xuất khác. Hãy dùng thư mục mới.")
        return info
    with TemporaryDirectory(dir=out.parent, prefix=".export-") as temp:
        stage = Path(temp) / "inference"
        export(copy.deepcopy(config), base_model=model, save_path=str(stage))
        post = yaml.safe_load((stage / "inference.yml").read_bytes())["PostProcess"]
        if post["name"] != "CTCLabelDecode" or post["character_dict"] != alphabet:
            raise ValueError("Từ điển của bản xuất khác mô hình gốc")
        info = {"best_sha256": best_hash, "files": {f: file_hash(stage / f) for f in files}}
        write_json(stage / "source.json", info)
        stage.rename(out)
    return info


def run(args):
    import cv2
    import yaml
    from v31_prepare import ALPHABET_SHA256, DICT_PATH, MAX_CHARS, read_dictionary
    root, work = args.paddle_root.resolve(), args.work_dir.resolve()
    revision = verify_repo(root)
    weights_hash = verify_weights(args.weights)
    dictionary, _ = read_dictionary(root)
    dict_path = root / DICT_PATH
    original = dict_path.read_text(encoding="utf-8").splitlines()
    alphabet = original + [" "]
    codes = {c: i+1 for i, c in enumerate(alphabet)}
    data = work / "data"
    manifest = read_json(data / "manifest.json")
    if (manifest["alphabet_sha256"] != ALPHABET_SHA256 or manifest["version"] != "V3.1"
            or not 0 < manifest["max_length"] <= MAX_CHARS or not 0 < manifest["val_pages"] <= 800):
        raise ValueError("Dữ liệu không khớp giao thức V3.1")
    print("Đang đối chiếu chỉ mục và SHA-256 của ảnh dòng…", flush=True)
    train, val = [read_index(data, name, manifest[name], dictionary, manifest["max_length"])
                  for name in ["train", "val"]]
    sys.path.insert(0, str(root))
    import paddle
    from ppocr.losses.rec_multi_loss import MultiLoss
    from ppocr.modeling.architectures import build_model
    if paddle.__version__ != "3.2.2":
        raise RuntimeError("Cần paddlepaddle hoặc paddlepaddle-gpu 3.2.2")
    paddle.set_device(args.device)
    cv2.setNumThreads(1)
    paddle.seed(args.seed)
    config = yaml.safe_load((root / "configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml").read_bytes())
    config["Global"].update(character_dict_path=str(dict_path), use_gpu=args.device != "cpu",
                            distributed=False)
    n = len(alphabet)+1
    config["Architecture"]["Head"]["out_channels_list"] = {
        "CTCLabelDecode": n, "NRTRLabelDecode": n+3}
    model = build_model(config["Architecture"])
    criterion = MultiLoss(**copy.deepcopy(config["Loss"]))
    opt = paddle.optimizer.Adam(learning_rate=args.lr, parameters=model.parameters(),
                                weight_decay=3e-5, grad_clip=paddle.nn.ClipGradByGlobalNorm(5.0))
    folder = work / "training"
    folder.mkdir(exist_ok=True)
    spec = {"version": "V3.1", "revision": revision, "weights_sha256": weights_hash,
            "alphabet_sha256": ALPHABET_SHA256, "manifest_sha256": file_hash(data / "manifest.json"),
            "trainer_sha256": hashlib.sha256(Path(__file__).read_text(encoding="utf-8").encode()).hexdigest(),
            "paddle": paddle.__version__, "device": args.device, "seed": args.seed,
            "batch_size": args.batch_size, "lr": args.lr, "update_bn": args.update_bn,
            "train_lines": len(train),
            "val_lines": len(val), "objective": "CTCLoss + NRTRLoss",
            "selection": "highest dev line macro AR among completed fine-tuned epochs"}
    latest = folder / "latest.pd"
    history = []
    if latest.exists():
        if not args.resume:
            raise ValueError(f"Đã có {latest}. Dùng --resume hoặc chọn --work-dir mới.")
        state = paddle.load(str(latest))
        if state["spec"] != spec:
            raise ValueError("Cấu hình hoặc dữ liệu đã đổi. Không thể tiếp tục checkpoint cũ.")
        strict_load(model, state["model"])
        opt.set_state_dict(state["optimizer"])
        history = state["history"]
        del state
        if history[-1]["epoch"] > args.epochs:
            raise ValueError("--epochs phải ít nhất bằng số epoch đã chạy")
    else:
        if (work / "export").exists():
            raise ValueError("Đã có bản xuất nhưng thiếu trạng thái huấn luyện")
        strict_load(model, paddle.load(str(args.weights)))
        before = score_lines(model, val, args.batch_size, alphabet)
        history.append({"epoch": 0, "dev_line_ar": before})
        print(f"AR dòng ban đầu {before:.4f}% trên {len(val)} mẫu dev", flush=True)
    if (work / "export").exists() and len(history) <= args.epochs:
        raise ValueError("Đã xuất mô hình. Dùng thư mục mới khi thay đổi số epoch.")
    for epoch in range(len(history), args.epochs+1):
        start = time.monotonic()
        loss = train_epoch(model, train, args, epoch, codes, criterion, opt)
        metric = score_lines(model, val, args.batch_size, alphabet)
        record = {"epoch": epoch, "loss": loss, "dev_line_ar": metric,
                  "seconds": round(time.monotonic()-start, 3)}
        if epoch == 1 or metric > max(r["dev_line_ar"] for r in history[1:]):
            best = folder / f"epoch_{epoch:02d}.pdparams"
            save_state(model.state_dict(), best)
            record.update(checkpoint=best.name, sha256=file_hash(best))
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        save_state({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "spec": spec, "history": history}, latest)
        write_json(folder / "history.json", {"spec": spec, "history": history})
    best = max(history[1:], key=lambda r: r["dev_line_ar"])
    path = folder / best["checkpoint"]
    if file_hash(path) != best["sha256"] or best["sha256"] == weights_hash:
        raise ValueError("Sai checkpoint đã chọn")
    del opt
    strict_load(model, paddle.load(str(path)))
    model.eval()
    exported = export_rec(model, config, work / "export", original, best["sha256"])
    report = {"spec": spec, "history": history, "best": best, "export": exported,
              "dev_delta_pp": best["dev_line_ar"] - history[0]["dev_line_ar"]}
    write_json(folder / "summary.json", report)
    print(f"Chọn epoch {best['epoch']} · AR dòng dev {best['dev_line_ar']:.4f}% · {work / 'export'}")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--paddle-root", type=Path, default=PADDLE_ROOT)
    cli.add_argument("--weights", type=Path, default=WEIGHTS)
    cli.add_argument("--work-dir", type=Path, required=True)
    cli.add_argument("--device", choices=["cpu", "gpu:0", "gpu:1"], default="gpu:0")
    cli.add_argument("--epochs", type=int, default=3)
    cli.add_argument("--batch-size", type=int, default=16)
    cli.add_argument("--seed", type=int, default=14)
    cli.add_argument("--lr", type=float, default=5e-5)
    cli.add_argument("--update-bn", action="store_true", help="Cập nhật cả thống kê BatchNorm (thử nghiệm)")
    cli.add_argument("--resume", action="store_true", help="Tiếp tục từ cuối epoch đã lưu")
    args = cli.parse_args()
    if min(args.epochs, args.batch_size) < 1 or not 0 < args.lr < 1:
        cli.error("Kiểm tra --epochs, --batch-size, --lr")
    run(args)


if __name__ == "__main__":
    main()
