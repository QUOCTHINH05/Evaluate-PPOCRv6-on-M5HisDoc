"""Kiểm tra notebook 08 không cần Paddle, Kaggle hoặc nội dung nhãn."""
import hashlib
import io
import json
import sys
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import nbformat

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from kaggle_evidence import bundle, discover, export_bytes, summary
from make_final_notebook import DEST, SOURCES, build_notebook


class Notebook08(unittest.TestCase):
    def test_exact_notebook_and_sources(self):
        saved = nbformat.read(DEST, as_version=4)
        self.assertEqual(saved, build_notebook())
        code = [c.source for c in saved.cells if c.cell_type == "code"]
        self.assertNotIn("03_predictions", str(SOURCES))
        self.assertFalse(any(c.outputs for c in saved.cells if c.cell_type == "code"))
        with TemporaryDirectory() as work, patch("tempfile.mkdtemp", return_value=work), redirect_stdout(io.StringIO()):
            state = {}
            exec(code[0], state)
            exec(code[1], state)
            for f in SOURCES:
                self.assertEqual((Path(work)/"02_code"/f).read_text(encoding="utf-8"),
                                 (CODE/f).read_text(encoding="utf-8"))
            self.assertFalse((Path(work)/"03_predictions").exists())
            with self.assertRaises(RuntimeError):
                exec(code[5], state)  # Chưa hoàn tất dự đoán
            self.assertIn("gpu-check", code[3])
            self.assertIn("check_freeze.py", code[3])
            self.assertNotIn("final_score.py", code[4])

    def test_model_only_and_reject_altered_bytes(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            folder = root / "R/export_2"
            folder.mkdir(parents=True)
            files = {f"inference.{ext}": ext.encode() for ext in ("pdiparams", "json", "yml")}
            hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
            for key, value in files.items():
                (folder / key).write_bytes(value)
            self.assertEqual(export_bytes(root, hashes), files)
            for name, prefix in (("SN14_v33_full.zip", "R/export_2/"), ("SN14_R2_inference.zip", "")):
                with zipfile.ZipFile(root/name, "w") as z:
                    for key, value in files.items():
                        z.writestr(prefix+key, value)
                    z.writestr("validation/v33.jsonl", "unused")
                self.assertEqual(export_bytes(root/name, hashes), files)
                self.assertIsNone(export_bytes(root/name, {**hashes, "inference.json": "invalid"}))
            (root/"split_test.txt").touch()
            (root/"M5HisDoc_regular").mkdir()
            data, models = discover(root)
            self.assertEqual(data, [root])
            self.assertEqual(len(models), 3)

    def test_interrupted_attempt_resumes_within_session(self):
        code = [c.source for c in build_notebook().cells if c.cell_type == "code"]
        with TemporaryDirectory() as work, patch("tempfile.mkdtemp", return_value=work), redirect_stdout(io.StringIO()):
            state = {}
            exec(code[0], state)
            root = Path(work)
            logs = root / "logs"
            logs.mkdir()

            def interrupted(name, command):
                self.assertEqual(name, "predict-01")
                self.assertIn("02_code/final_predict.py", command)
                self.assertIn("test", command)
                self.assertNotIn("--limit", command)
                (logs/(name+".log")).touch()
                (root/"cache/key").mkdir(parents=True)
                (root/"cache/key/partial.json").touch()
                raise KeyboardInterrupt

            state.update(LOGS=logs, PY=sys.executable, DATA=root, run_logged=interrupted)
            with self.assertRaises(KeyboardInterrupt):
                exec(code[4], state)
            self.assertFalse((root/"04_results/timing.json").exists())

            def resume(name, command):
                self.assertEqual(name, "predict-02")
                self.assertIn(str(root), command)
                raise KeyboardInterrupt

            state["run_logged"] = resume
            with self.assertRaises(KeyboardInterrupt):
                exec(code[4], state)
            self.assertEqual(state["cached"], 1)

    def test_macro_deltas_and_zip_allowlist(self):
        texts = {m: {"a": "", "b": "乙"} for m in ("baseline", "proposed", "r2")}
        rows = [dict(n=n, **{m+"_"+field: (ar if field == "ar" else 0)
                             for m, ar in zip(texts, values) for field in ("s", "d", "i", "ar")})
                for n, values in [(1, (0, 0, 0)), (100, (-50, 30, 90))]]
        scores, pairs = summary(rows, texts)
        self.assertEqual(scores["r2"]["empty"], 1)
        self.assertEqual(scores["r2"]["ar_percent"], 45)
        self.assertEqual(pairs["r2_vs_proposed"], dict(delta_pp=30, better=1, equal=1, worse=0))
        with TemporaryDirectory() as work:
            root = Path(work)
            (root/"summary.json").write_text("{}", encoding="utf-8")
            (root/"labels.txt").touch()
            target = root/"result.zip"
            bundle(root, ["summary.json"], target)
            with zipfile.ZipFile(target) as z:
                self.assertEqual(set(z.namelist()), {"summary.json", "manifest.json"})
                self.assertEqual(json.loads(z.read("manifest.json"))["summary.json"],
                                 hashlib.sha256(b"{}").hexdigest())
