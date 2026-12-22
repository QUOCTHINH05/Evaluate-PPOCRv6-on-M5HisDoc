"""V3.3 · Học tiếp B2, so sánh lấy mẫu đều U và tăng mẫu chữ hiếm R."""
import argparse
import copy
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from predict import write_json
from prepare_data import id_text
from v31_fetch import PADDLE_ROOT, verify_repo
from v31_prepare import MAX_CHARS, sha
from v31_train import (export_rec, file_hash, read_index, save_state, score_lines,
                       strict_load, train_epoch)
from v32_train import NewClassAdam, build, draw, infer_lines, novel_metrics
from v33_prepare import B2, BRANCHES, EXTENDED, STAGES, THRESHOLD, WEIGHT, check_data

RARE_SHARE = 0.25
MAX_REPEATS = 3


def plan_indices(labels, counts, count, seed, branch):
    """R giữ mẫu U, thay một số dòng thường bằng dòng hiếm. Chỉ số thuộc tập train."""
    if branch not in BRANCHES or not 0 < count <= len(labels):
        raise ValueError("Cần hai mốc có tổng số mẫu không vượt số dòng train")
    rare = {c: n for c, n in counts.items() if 0 < n < THRESHOLD}
    eligible = {}
    for i, line in enumerate(labels):
        present = [rare[c] for c in line if c in rare]
        if present:
            eligible[i] = min(present)
    if not eligible:
        raise ValueError("Tập train thiếu dòng có ký tự hiếm")
    order = draw(range(len(labels)), count, seed)
    ordinary = [pos for pos, i in enumerate(order) if i not in eligible]
    before = count - len(ordinary)
    target = min(round(count * RARE_SHARE), len(eligible) * MAX_REPEATS)
    if branch == "R" and target > before:
        rng = random.Random(seed + 33)
        # Mỗi dòng còn tối đa 3 vé trừ số lượt trong mẫu U. Lấy mẫu có trọng số
        # không hoàn lại trên vé, ưu tiên chữ ít gặp theo 1/sqrt(tần suất).
        used = set(order)
        tickets = [(rng.expovariate(1 / math.sqrt(n)), i)
                   for i, n in eligible.items() for _ in range(MAX_REPEATS - int(i in used))]
        slots = rng.sample(ordinary, target - before)
        for pos, (_, index) in zip(slots, sorted(tickets)[:len(slots)], strict=True):
            order[pos] = index
    repetitions = Counter(order)
    exposure = Counter(c for i in order for c in labels[i] if c in rare)
    stats = dict(samples=len(order), distinct=len(repetitions), max_repeats=max(repetitions.values()),
                 eligible_lines=len(eligible), uniform_rare_lines=before,
                 sampled_rare_lines=sum(i in eligible for i in order),
                 rare_classes_seen=len(exposure), rare_occurrences=exposure.total(),
                 order_sha256=sha(id_text(map(str, order)).encode()))
    return order, stats


def line_report(model, dev, novel, alphabet, counts, batch_size):
    pairs = list(infer_lines(model, novel, batch_size, alphabet))
    report = novel_metrics(pairs, set(counts))
    report["dev_line_ar"] = score_lines(model, dev, batch_size, alphabet)
    groups = {}
    for key, start, stop in (("10_19", 10, 20), ("20_99", 20, THRESHOLD),
                             ("rare", 10, THRESHOLD), ("100_plus", THRESHOLD, math.inf)):
        chars = {c for c, n in counts.items() if start <= n < stop}
        subset = [(gt, pred) for gt, pred in pairs if chars.intersection(gt)]
        if subset:
            # Đếm cả dự đoán sai trên các dòng còn lại khi tính precision của nhóm.
            item = novel_metrics(pairs, chars)
            item.update(lines=len(subset), line_ar=novel_metrics(subset, chars)["novel_line_ar"])
            item.pop("novel_line_ar")
            groups[key] = item
    report["groups"] = groups
    return report


def train(args):
    root, work = args.paddle_root.resolve(), args.work_dir.resolve()
    revision = verify_repo(root)
    folder, data = work / args.branch, work / "data"
    folder.mkdir(exist_ok=True)
    manifest, old, chars, counts = check_data(data)
    if file_hash(work / WEIGHT) != B2:
        raise ValueError("Sai trọng số B2 đã chốt")
    train_rows, dev, more = [read_index(data, k, manifest[k], set(old if k == "val" else chars),
                                       MAX_CHARS) for k in ("train", "val", "expanded")]
    added = set(counts)
    novel = [r for r in more if added.intersection(r[1])]
    if not novel:
        raise ValueError("Thiếu mẫu dev có chữ bổ sung")
    args.epochs, args.update_bn = len(STAGES), False
    samples = args.stage_steps * args.batch_size
    order, stats = plan_indices([r[1] for r in train_rows], counts, samples*args.epochs,
                                args.seed, args.branch)
    print("Lấy mẫu", args.branch, stats, flush=True)
    sys.path.insert(0, str(root))
    import paddle
    from ppocr.losses.rec_multi_loss import MultiLoss
    if paddle.__version__ != "3.2.2":
        raise RuntimeError("Cần PaddlePaddle 3.2.2")
    paddle.set_device(args.device)
    cv2.setNumThreads(1)
    np.random.seed(args.seed)
    paddle.seed(args.seed)
    alphabet = chars + [" "]
    codes = {c: i+1 for i, c in enumerate(alphabet)}
    spec = dict(version="V3.3", branch=args.branch, mode=manifest["mode"], anchor_sha256=B2,
                alphabet_sha256=EXTENDED, manifest_sha256=file_hash(data / "manifest.json"),
                source_sha256=manifest["source_sha256"], revision=revision, paddle=paddle.__version__,
                device=args.device, seed=args.seed, batch_size=args.batch_size, lr=args.lr,
                new_multiplier=args.new_multiplier, stage_steps=args.stage_steps, stages=args.epochs,
                update_bn=False, train_lines=len(train_rows), dev_lines=len(dev), novel_lines=len(novel))
    latest = folder / "latest.pd"
    model, config = build(root, data / "dictionary.txt", len(chars), args.device)
    criterion = MultiLoss(**copy.deepcopy(config["Loss"]))
    adam = paddle.optimizer.Adam(learning_rate=args.lr, parameters=model.parameters(), weight_decay=3e-5,
                                 grad_clip=paddle.nn.ClipGradByGlobalNorm(5.0))
    opt = NewClassAdam(adam, model, len(old), len(added), args.new_multiplier)

    def measure():
        return line_report(model, dev, novel, alphabet, counts, args.batch_size)

    if latest.exists():
        state = paddle.load(str(latest))
        if state["spec"] != spec or state["sampling"] != stats:
            raise ValueError("Đổi tham số, mã hoặc dữ liệu. Chọn thư mục mới.")
        history = state["history"]
        strict_load(model, state["model"])
        adam.set_state_dict(state["optimizer"])
        del state
        print("Tiếp tục sau bước", history[-1]["steps"], flush=True)
    else:
        if (folder / "summary.json").exists():
            raise ValueError("Thiếu trạng thái Adam trong thư mục cũ")
        strict_load(model, paddle.load(str(work / WEIGHT)))
        history = [dict(stage=0, steps=0, **measure())]
        print("B2", json.dumps(history[0]), flush=True)
        if args.branch == "U":
            model.eval()
            export_rec(model, config, work / "B2", chars, B2)
    for stage in STAGES:
        if stage < len(history):
            continue
        started = time.monotonic()
        subset = [train_rows[i] for i in order[(stage-1)*samples:stage*samples]]
        loss = train_epoch(model, subset, args, stage, codes, criterion, opt)
        record = dict(stage=stage, steps=stage*args.stage_steps, loss=loss, **measure())
        path = folder / f"stage_{stage}.pdparams"
        save_state(model.state_dict(), path)
        record.update(sha256=file_hash(path), seconds=round(time.monotonic()-started, 3))
        history.append(record)
        save_state(dict(spec=spec, sampling=stats, history=history, model=model.state_dict(),
                        optimizer=adam.state_dict()), latest)
        print(args.branch, json.dumps(record), flush=True)
    del opt, adam
    for stage in STAGES:
        rec = history[stage]
        path = folder / f"stage_{stage}.pdparams"
        if file_hash(path) != rec["sha256"]:
            raise ValueError(f"Checkpoint không khớp {path}")
        strict_load(model, paddle.load(str(path)))
        model.eval()
        rec["export"] = export_rec(model, config, folder/f"export_{stage}", chars, rec["sha256"])
    write_json(folder / "summary.json", dict(spec=spec, sampling=stats, history=history))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work-dir", required=True, type=Path)
    cli.add_argument("--paddle-root", type=Path, default=PADDLE_ROOT)
    cli.add_argument("--branch", choices=BRANCHES, required=True)
    cli.add_argument("--device", choices=("cpu", "gpu:0", "gpu:1"), default="gpu:0")
    cli.add_argument("--batch-size", type=int, default=16)
    cli.add_argument("--stage-steps", type=int, default=1350)
    cli.add_argument("--seed", type=int, default=14)
    cli.add_argument("--lr", type=float, default=5e-6)
    cli.add_argument("--new-multiplier", type=float, default=10)
    args = cli.parse_args()
    if min(args.batch_size, args.stage_steps) < 1 or not 0 < args.lr < 1 or not 1 <= args.new_multiplier <= 100:
        cli.error("Kiểm tra batch, số bước, LR và hệ số cập nhật")
    train(args)
