"""V3.2 · Hai nhánh cùng ngân sách từ checkpoint V3.1, mỗi nhánh lưu hai mốc."""
import argparse
import copy
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np
import yaml
from rapidfuzz.distance import Levenshtein

from predict import read_json, write_json
from v31_fetch import PADDLE_ROOT, verify_repo
from v31_prepare import ALPHABET_SHA256, DICT_PATH, MAX_CHARS, read_dictionary
from v31_train import (batches, decode, export_rec, file_hash, read_index, save_state,
                       score_lines, strict_load, train_epoch)
from v32_prepare import (ANCHOR, BRANCHES, EXTENDED, STAGES, WEIGHT, dictionaries,
                         source_hash)

# (trục lớp, số token đầu, số token cuối). NRTR giữ thêm một hàng sau dấu cách.
HEADS = {
    "head.ctc_head.fc.weight": (1, 1, 1),
    "head.ctc_head.fc.bias": (0, 1, 1),
    "head.gtc_head.embedding.embedding.weight": (0, 4, 2),
    "head.gtc_head.tgt_word_prj.weight": (1, 4, 2),
}


def expand(params, original, extra, donors, seed):
    """Chèn ngay trước dấu cách. Tất cả hàng cũ, kể cả token đặc biệt, được giữ nguyên."""
    if (not extra or len(set(original + extra)) != len(original) + len(extra)
            or " " in original + extra or not set(donors) <= set(extra)):
        raise ValueError("Từ điển mở rộng có ký tự trùng hoặc không hợp lệ")
    indices = {c: i for i, c in enumerate(original)}
    rng = np.random.default_rng(seed)
    result = dict(params)
    for key, (axis, prefix, suffix) in HEADS.items():
        old = np.moveaxis(params[key], axis, 0)
        start = prefix + len(original)
        if len(old) != start + suffix:
            raise ValueError(f"Sai kích thước lớp gốc {key}")
        mean = old[prefix:start].mean(axis=0)
        new = np.repeat(mean[None], len(extra), axis=0)
        ctc = key.startswith("head.ctc_head.")
        if not ctc:
            new += rng.normal(0, float(old[prefix:start].std()) * 0.25, new.shape).astype(old.dtype)
        for i, c in enumerate(extra):
            if c in donors:
                donor = old[prefix + indices[donors[c]]]
                new[i] = 0.90 * donor + 0.10 * mean if ctc else donor
        # Tổ hợp lồi cả weight và bias bảo toàn argmax CTC cũ trước fine-tune,
        # cả khi mọi logit đều âm. Một độ lệch nhỏ tránh hòa điểm do làm tròn.
        if key == "head.ctc_head.fc.bias":
            new -= 0.01
        joined = np.concatenate([old[:start], new, old[start:]], axis=0)
        result[key] = np.ascontiguousarray(np.moveaxis(joined, 0, axis))
    return result


def infer_lines(model, rows, batch, alphabet):
    import paddle
    model.eval()
    with paddle.no_grad():
        for x, labels in batches(rows, batch):
            predictions = model(x).argmax(-1).numpy().tolist()
            for truth, ids in zip(labels, predictions, strict=True):
                yield truth, decode(ids, alphabet)


def choose_donors(pairs, extra):
    """Chỉ căn chỉnh ảnh dòng train với nhãn train. Không dùng cặp nhầm trên validation."""
    counts = defaultdict(Counter)
    possible = Counter()
    for truth, pred in pairs:
        possible.update(c for c in truth if c in extra)
        for op in Levenshtein.editops(truth, pred):
            if op.tag == "replace" and truth[op.src_pos] in extra:
                counts[truth[op.src_pos]][pred[op.dest_pos]] += 1
    donors = {}
    for c, hist in counts.items():
        best, n = hist.most_common(1)[0]
        if n >= 2 and n >= 0.35 * possible[c]:
            donors[c] = best
    return donors


def novel_metrics(pairs, extra):
    ar = []
    total = predicted = correct = 0
    for label, text in pairs:
        ops = Levenshtein.editops(label, text)
        ar.append(100 * (1 - len(ops)/len(label)))
        n = sum(c in extra for c in label)
        total += n
        predicted += sum(c in extra for c in text)
        correct += n - sum(op.tag != "insert" and label[op.src_pos] in extra for op in ops)
    if not total:
        raise ValueError("Thiếu mẫu dev chứa chữ mới")
    return dict(novel_line_ar=fmean(ar), new_chars=total, new_predicted=predicted,
                new_correct=correct, new_recall=100*correct/total,
                new_precision=100*correct/predicted if predicted else None)


class NewClassAdam:
    """Nhân riêng độ dịch chuyển sau bước Adam. Nhân gradient trước Adam có thể bị chuẩn hóa."""
    def __init__(self, opt, model, n_old, n_added, multiplier):
        self.opt = opt
        self.multiplier = multiplier
        self.slices = []
        params = dict(model.named_parameters())
        for key, (axis, prefix, _) in HEADS.items():
            start = prefix + n_old
            region = (slice(None),)*axis + (slice(start, start+n_added),)
            self.slices.append((params[key], region))

    def step(self):
        import paddle
        with paddle.no_grad():
            original = [param[region].clone() for param, region in self.slices]
            self.opt.step()
            for (param, region), before in zip(self.slices, original):
                param[region] = before + (param[region] - before) * self.multiplier

    def clear_grad(self):
        self.opt.clear_grad()


def draw(rows, count, seed):
    """Lấy mẫu không lặp tới khi hết một lượt, rồi xáo lại nếu A cần thêm dòng."""
    if not rows or count < 1:
        raise ValueError("Thiếu dòng hoặc số bước cập nhật")
    rng = random.Random(seed)
    result = []
    while len(result) < count:
        result.extend(rng.sample(rows, min(len(rows), count-len(result))))
    return result


def build(root, dictionary, n, device):
    from ppocr.modeling.architectures import build_model
    config = yaml.safe_load((root / "configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml").read_bytes())
    config["Global"].update(character_dict_path=str(dictionary), use_gpu=device != "cpu",
                            distributed=False)
    config["Architecture"]["Head"]["out_channels_list"] = {
        "CTCLabelDecode": n+2, "NRTRLabelDecode": n+5}
    return build_model(config["Architecture"]), config


def train(args):
    root, work = args.paddle_root.resolve(), args.work_dir.resolve()
    revision = verify_repo(root)
    read_dictionary(root)
    data, folder = work / "data", work / args.branch
    folder.mkdir(exist_ok=True)
    manifest = read_json(data / "manifest.json")
    checked_source = source_hash()
    if (manifest["version"] != "V3.2" or manifest["source_sha256"] != checked_source
            or manifest["anchor_sha256"] != ANCHOR or file_hash(work / WEIGHT) != ANCHOR):
        raise ValueError("Sai checkpoint V3.1 hoặc mã đã thay đổi từ lúc chuẩn bị dữ liệu")
    old, full = dictionaries(data)
    extra = full[len(old):]
    new = set(extra)
    expanded = args.branch == "B"
    chars = full if expanded else old
    alphabet = chars + [" "]
    codes = {c: i+1 for i, c in enumerate(alphabet)}
    all_rows, dev, more = [read_index(data, k, manifest[k], set(old if k == "val" else full), MAX_CHARS)
                           for k in ("train", "val", "expanded")]
    novel_dev = [r for r in more if new.intersection(r[1])]
    novel_train = [r for r in all_rows if new.intersection(r[1])]
    rows = all_rows if expanded else [r for r in all_rows if not new.intersection(r[1])]
    if not novel_train or not novel_dev or len(all_rows)-len(novel_train) != manifest["control_lines"]:
        raise ValueError("Thiếu dòng cho nhánh A hoặc B")
    sys.path.insert(0, str(root))
    import paddle
    from ppocr.losses.rec_multi_loss import MultiLoss
    if paddle.__version__ != "3.2.2":
        raise RuntimeError("Cần PaddlePaddle 3.2.2")
    paddle.set_device(args.device)
    cv2.setNumThreads(1)
    np.random.seed(args.seed)
    paddle.seed(args.seed)
    args.epochs, args.update_bn = len(STAGES), False
    spec = dict(version="V3.2", branch=args.branch, mode=manifest["mode"], anchor_sha256=ANCHOR,
                alphabet_sha256=EXTENDED if expanded else ALPHABET_SHA256,
                manifest_sha256=file_hash(data / "manifest.json"), source_sha256=checked_source,
                revision=revision, paddle=paddle.__version__, device=args.device, seed=args.seed,
                batch_size=args.batch_size, lr=args.lr, new_multiplier=args.new_multiplier if expanded else 1,
                stage_steps=args.stage_steps, stages=args.epochs, train_lines=len(rows),
                dev_lines=len(dev), novel_lines=len(novel_dev), update_bn=False)
    latest = folder / "latest.pd"
    history, donors = [], {}
    if latest.exists():
        state = paddle.load(str(latest))
        if state["spec"] != spec:
            raise ValueError("Thông số khác lần trước, hãy dùng thư mục mới")
        history, donors = state["history"], state["donors"]
    elif (folder / "summary.json").exists():
        raise ValueError("Không tìm thấy trạng thái Adam để tiếp tục")
    elif expanded:
        print("Tìm ký tự khởi tạo trên", len(novel_train), "dòng train", flush=True)
        # Giữ tên tham số Adam của B giống nhau khi chạy mới và khi khôi phục.
        with paddle.utils.unique_name.guard():
            anchor, _ = build(root, root / DICT_PATH, len(old), args.device)
        strict_load(anchor, paddle.load(str(work / WEIGHT)))
        donors = choose_donors(infer_lines(anchor, novel_train, args.batch_size, old+[" "]), new)
        del anchor
        print("Khởi tạo theo căn chỉnh train", len(donors), "/", len(extra), flush=True)
    model, config = build(root, data/"dictionary.txt" if expanded else root/DICT_PATH, len(chars), args.device)
    loss_fn = MultiLoss(**copy.deepcopy(config["Loss"]))
    adam = paddle.optimizer.Adam(learning_rate=args.lr, parameters=model.parameters(), weight_decay=3e-5,
                                 grad_clip=paddle.nn.ClipGradByGlobalNorm(5.0))
    optimizer = NewClassAdam(adam, model, len(old), len(extra), args.new_multiplier) if expanded else adam

    def metrics():
        return dict(dev_line_ar=score_lines(model, dev, args.batch_size, alphabet),
                    **novel_metrics(infer_lines(model, novel_dev, args.batch_size, alphabet), new))

    if history:
        strict_load(model, state["model"])
        adam.set_state_dict(state["optimizer"])
        del state
    else:
        params = paddle.load(str(work / WEIGHT), return_numpy=True)
        strict_load(model, expand(params, old, extra, donors, args.seed) if expanded else params)
        del params
        history.append(dict(stage=0, steps=0, **metrics()))
        print(args.branch, history[0], flush=True)
        if not expanded:
            export_rec(model, config, work/"v31", old, ANCHOR)
    samples = args.stage_steps * args.batch_size
    order = draw(rows, samples * len(STAGES), args.seed)
    for stage in STAGES:
        if stage < len(history):
            continue
        start = time.monotonic()
        loss = train_epoch(model, order[(stage-1)*samples:stage*samples],
                           args, stage, codes, loss_fn, optimizer)
        rec = dict(stage=stage, steps=stage*args.stage_steps, loss=loss, **metrics())
        path = folder / f"stage_{stage}.pdparams"
        save_state(model.state_dict(), path)
        rec.update(sha256=file_hash(path), seconds=round(time.monotonic()-start, 3))
        history.append(rec)
        save_state(dict(spec=spec, history=history, donors=donors, model=model.state_dict(),
                        optimizer=adam.state_dict()), latest)
        print(args.branch, json.dumps(rec, ensure_ascii=False), flush=True)
    # Chỉ xuất sau khi trạng thái Adam đã lưu. Khi bị ngắt lúc xuất, nạp lại đúng
    # checkpoint đó thay vì học lại và có thể sinh trọng số khác.
    del optimizer, adam
    for stage in STAGES:
        rec = history[stage]
        path = folder / f"stage_{stage}.pdparams"
        if file_hash(path) != rec["sha256"]:
            raise ValueError(f"Sai checkpoint {path}")
        strict_load(model, paddle.load(str(path)))
        model.eval()
        rec["export"] = export_rec(model, config, folder/f"export_{stage}", chars, rec["sha256"])
    write_json(folder / "summary.json", dict(spec=spec, history=history, donors=donors))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work-dir", type=Path, required=True)
    cli.add_argument("--paddle-root", type=Path, default=PADDLE_ROOT)
    cli.add_argument("--branch", choices=BRANCHES, required=True)
    cli.add_argument("--device", choices=["cpu", "gpu:0", "gpu:1"], default="gpu:0")
    cli.add_argument("--batch-size", type=int, default=16)
    cli.add_argument("--stage-steps", type=int, default=2700)
    cli.add_argument("--seed", type=int, default=14)
    cli.add_argument("--lr", type=float, default=1e-5)
    cli.add_argument("--new-multiplier", type=float, default=10)
    args = cli.parse_args()
    if min(args.batch_size, args.stage_steps) < 1 or not 0 < args.lr < 1 or not 1 <= args.new_multiplier <= 100:
        cli.error("Kiểm tra batch, số bước, LR hoặc hệ số lớp mới")
    train(args)
