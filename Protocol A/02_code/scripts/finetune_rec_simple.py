"""
Fine-tune PP-OCRv6_medium_rec on Protocol A line crops via PaddleOCR tools/train.py.

Generic PaddleOCR wrapper used for the initial fine-tune. Its default inputs
are the full train manifest and expanded validation manifest, and its output
directories are named rec_finetune_init / finetune_init. The final training
stages are recorded in the chunk configs under 02_code/configs/finetune_full/.

  python 02_code/scripts/finetune_rec_simple.py --config 02_code/configs/default.yaml
  python 02_code/scripts/finetune_rec_simple.py --config 02_code/configs/default.yaml --epochs 5
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
PADDLEOCR_REPO = (
    Path(sys.prefix)
    / "Lib"
    / "site-packages"
    / "paddlex"
    / "repo_manager"
    / "repos"
    / "PaddleOCR"
)
PRETRAIN_URL = (
    "https://paddle-model-ecology.bj.bcebos.com/paddlex/"
    "official_pretrained_model/PP-OCRv6_medium_rec_pretrained.pdparams"
)


def run(cmd: list[str], cwd: Path, env: dict | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    merged = os.environ.copy()
    if env:
        merged.update(env)
    subprocess.run(cmd, cwd=str(cwd), check=True, env=merged)


def rel_str(path: Path, root: Path) -> str:
    """Path relative to the project root, for paths persisted to config files."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def ensure_pretrained(path: Path) -> None:
    if path.exists() and path.stat().st_size > 1_000_000:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    import urllib.request

    print(f"Downloading pretrained -> {path}")
    urllib.request.urlretrieve(PRETRAIN_URL, path)


def find_best_checkpoint(ckpt_dir: Path) -> Path | None:
    for name in ("best_accuracy.pdparams", "best_model.pdparams"):
        p = ckpt_dir / name
        if p.exists():
            return p
    latest = ckpt_dir / "latest.pdparams"
    return latest if latest.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--use-gpu", action="store_true", help="Train on GPU (requires paddlepaddle-gpu)")
    args = parser.parse_args()

    root = args.project_root.resolve()
    if not PADDLEOCR_REPO.is_dir():
        raise SystemExit(
            f"PaddleOCR training repo missing at {PADDLEOCR_REPO}. "
            "Run: python -m paddlex --install PaddleOCR -y"
        )

    dataset_out = root / "01_data" / "rec_finetune_init"
    out_dir = root / "02_code" / "outputs" / "finetune_init"
    ckpt_dir = out_dir / "checkpoints"
    infer_dir = out_dir / "inference"
    pretrain = out_dir / "pretrained" / "PP-OCRv6_medium_rec_pretrained.pdparams"
    train_yml = root / "02_code" / "configs" / "finetune_ppocrv6_train.yml"
    vendored_dict = root / "02_code" / "configs" / "ppocrv6_dict.txt"
    dict_path = (
        vendored_dict
        if vendored_dict.is_file()
        else PADDLEOCR_REPO / "ppocr" / "utils" / "dict" / "ppocrv6_dict.txt"
    )

    if not args.skip_prepare:
        run(
            [
                PY,
                str(root / "02_code" / "scripts" / "prepare_rec_finetune_data.py"),
                "--project-root",
                str(root),
                "--train-manifest",
                str(root / "01_data" / "manifest_train_quad.jsonl"),
                "--val-manifest",
                str(root / "01_data" / "manifest_val_expanded_quad.jsonl"),
                "--out",
                str(dataset_out),
            ],
            cwd=root,
        )

    ensure_pretrained(pretrain)

    with train_yml.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["Global"]["epoch_num"] = args.epochs
    cfg["Global"]["use_gpu"] = bool(args.use_gpu)
    cfg["Global"]["pretrained_model"] = rel_str(pretrain, root)
    cfg["Global"]["character_dict_path"] = rel_str(dict_path, root)
    cfg["Global"]["save_model_dir"] = rel_str(ckpt_dir, root)
    cfg["Global"]["save_inference_dir"] = rel_str(infer_dir, root)
    cfg["Optimizer"]["lr"]["learning_rate"] = args.lr
    cfg["Train"]["loader"]["batch_size_per_card"] = args.batch_size
    cfg["Eval"]["loader"]["batch_size_per_card"] = args.batch_size
    # ~1 eval per epoch, based on the actual prepared train list size.
    train_list = dataset_out / "train.txt"
    n_train = len(train_list.read_text(encoding="utf-8").splitlines()) if train_list.exists() else 0
    steps_per_epoch = max(1, n_train // max(1, args.batch_size))
    cfg["Global"]["eval_batch_step"] = [0, steps_per_epoch]
    work_yml = out_dir / "train_runtime.yml"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_yml.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    env = {"PYTHONPATH": str(PADDLEOCR_REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")}

    if not args.skip_train:
        run(
            [PY, str(PADDLEOCR_REPO / "tools" / "train.py"), "-c", str(work_yml)],
            cwd=root,
            env=env,
        )

    best = find_best_checkpoint(ckpt_dir)
    if not args.skip_export and best is not None:
        # Point Global.pretrained_model / checkpoints at best for export
        with work_yml.open(encoding="utf-8") as f:
            ecfg = yaml.safe_load(f)
        # export_model uses Global.pretrained_model or checkpoints
        stem = rel_str(best.with_suffix(""), root)
        ecfg["Global"]["pretrained_model"] = stem
        ecfg["Global"]["checkpoints"] = stem
        ecfg["Global"]["save_inference_dir"] = rel_str(infer_dir, root)
        export_yml = out_dir / "export_runtime.yml"
        export_yml.write_text(
            yaml.safe_dump(ecfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        infer_dir.mkdir(parents=True, exist_ok=True)
        run(
            [PY, str(PADDLEOCR_REPO / "tools" / "export_model.py"), "-c", str(export_yml)],
            cwd=root,
            env=env,
        )

    meta = {
        "strategy": "ppocrv6_medium_rec_finetune_paddleocr_tools",
        "dataset_dir": rel_str(dataset_out, root),
        "train_output": rel_str(out_dir, root),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "best_checkpoint": rel_str(best, root) if best else None,
        "rec_model_dir": rel_str(infer_dir, root) if infer_dir.exists() else None,
    }
    (out_dir / "finetune_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if infer_dir.exists() and any(infer_dir.glob("*")):
        cfg_path = root / "02_code" / "configs" / "default.yaml"
        with cfg_path.open(encoding="utf-8") as f:
            scfg = yaml.safe_load(f)
        scfg.setdefault("proposed", {})["rec_model_dir"] = rel_str(infer_dir, root)
        scfg["proposed"]["preprocess"] = "none"
        scfg["proposed"]["rotate"] = "auto"
        with cfg_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(scfg, f, allow_unicode=True, sort_keys=False)
        print(f"Updated {cfg_path} proposed.rec_model_dir -> {infer_dir}")

    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
