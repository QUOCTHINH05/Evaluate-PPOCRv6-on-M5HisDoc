"""Các bất biến của bộ nhận dạng và notebook độc lập V3.1."""
import ast
import hashlib
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

import v31_train as trainer
from v31_bundle import source_files
from v31_fetch import verify_weights


class TestTraining(unittest.TestCase):
    def test_original_ctc_and_nrtr(self):
        codes = {"甲": 1, "乙": 2, "𠰥": 3}
        ctc, nrtr = trainer.encode("乙甲乙", codes)
        self.assertEqual(ctc, [2, 1, 2]+[0]*22)
        self.assertEqual(nrtr, [2, 5, 4, 5, 3]+[0]*20)
        self.assertEqual(trainer.encode("甲乙"*11+"甲", codes)[1][-1], 3)
        with self.assertRaises(ValueError):
            trainer.encode("甲乙"*12, codes)
        with self.assertRaises(KeyError):
            trainer.encode("丙", codes)

    def test_decode_blank_repeat_and_spaces(self):
        self.assertEqual(trainer.decode([0, 1, 1, 0, 1, 2, 3, 0], ["甲", "乙", " "]), "甲甲乙")
        self.assertEqual(trainer.decode([0, 0], ["甲"]), "")

    def test_wrong_checkpoint_rejected_before_loading(self):
        model = Mock()
        model.state_dict.return_value = {"fc": SimpleNamespace(shape=[192, 18710])}
        for params in [{"wrong": None}, {"fc": SimpleNamespace(shape=[192, 18709])}]:
            with self.assertRaises(ValueError):
                trainer.strict_load(model, params)
        model.set_state_dict.assert_not_called()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "corrupt.pdparams"
            path.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                verify_weights(path)

    @unittest.skipUnless(find_spec("cv2") and find_spec("numpy"), "Cần OpenCV và NumPy")
    def test_tampered_crop_and_index(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            crop = data / "train/image_0/0001.jpg"
            crop.parent.mkdir(parents=True)
            crop.write_bytes(b"encoded")
            index = data / "train.txt"
            index.write_bytes("train/image_0/0001.jpg\t甲\n".encode())
            info = {"list_sha256": trainer.file_hash(index), "kept": 1,
                    "crops_sha256": hashlib.sha256(hashlib.sha256(b"encoded").digest()).hexdigest()}
            args = (data, "train", info, {"甲"}, 23)
            self.assertEqual(trainer.read_index(*args), [(crop, "甲")])
            crop.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Ảnh"):
                trainer.read_index(*args)
            index.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "Chỉ mục"):
                trainer.read_index(*args)

    def test_notebook_matches_current_source(self):
        path = CODE / "notebooks/05_kaggle_v31.ipynb"
        book = json.loads(path.read_text(encoding="utf-8"))
        cells = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
        for source in cells:
            compile(source, str(path), "exec")
        raw = next(c for c in cells if c.startswith("SOURCE_JSON ="))
        payload, checksum = (ast.literal_eval(node.value) for node in ast.parse(raw).body[:2])
        self.assertEqual(hashlib.sha256(payload.encode()).hexdigest(), checksum)
        embedded = json.loads(payload)
        self.assertEqual(set(embedded), set(source_files()))
        for name in source_files():
            self.assertEqual(embedded[name], (CODE / name).read_text(encoding="utf-8"), name)
        self.assertNotIn("--split test", "".join(c for c in cells if c != raw))

    def test_notebook_pilot_full_and_restore(self):
        path = CODE / "notebooks/05_kaggle_v31.ipynb"
        book = json.loads(path.read_text(encoding="utf-8"))
        cells = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
        settings, unpack, setup, prepare, train, validate, finish = cells
        self.assertIn('run("check_freeze.py", "--check-models")', setup)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            for s in ("train", "val", "test"):
                (root / f"split_{s}.txt").touch()
            for folder in ("images", "label_textline"):
                (root / "M5HisDoc_regular" / folder).mkdir(parents=True)
            for mode, restore in (("pilot", False), ("full", False), ("full", True)):
                with self.subTest(mode=mode, restore=restore):
                    state = {}
                    source = settings.replace('MODE = "pilot"', f'MODE = "{mode}"')
                    source = source.replace('DATA_ROOT = None', f'DATA_ROOT = {str(root)!r}')
                    source = source.replace('/tmp/sn14_v31', root.as_posix())
                    source = source.replace('/kaggle/working', root.as_posix())
                    saved = root / "runs" / mode
                    if restore:
                        source = source.replace('RESTORE_ROOT = None', f'RESTORE_ROOT = {str(saved)!r}')
                    exec(source, state)
                    exec(unpack, state)
                    work = state["WORK"]
                    output = state["OUT"]
                    calls = []

                    def fake_run(name, *args):
                        calls.append((name, list(map(str, args))))
                        if name == "v31_prepare.py":
                            (work / "data").mkdir(parents=True)
                            meta = {"train_pages": state["train_pages"], "val_pages": state["dev_pages"],
                                    "train": {"kept": 9}, "val": {"kept": 5}}
                            (work / "data/manifest.json").write_text(json.dumps(meta), encoding="utf-8")
                        elif name == "v31_train.py":
                            (work / "training").mkdir()
                            (work / "training/epoch_01.pdparams").touch()
                            summary = {"best": {"epoch": 1, "sha256": "a"*64}, "history": [], "dev_delta_pp": 1}
                            (work / "training/summary.json").write_text(json.dumps(summary), encoding="utf-8")
                            (work / "export").mkdir()
                            for file in ("source.json", "inference.json", "inference.yml", "inference.pdiparams"):
                                (work / "export" / file).touch()
                        elif name == "v31_validate.py":
                            folder = work / "validation" / ("val_5" if mode == "pilot" else "val_all")
                            folder.mkdir(parents=True)
                            (folder / "comparison.csv").write_text("method\n", encoding="utf-8")
                        elif name == "v31_bundle.py":
                            out_path = Path(args[args.index("--output") + 1])
                            self.assertEqual(out_path.parent, root)
                            out_path.touch()
                        else:
                            self.fail(name)

                    state["run"] = fake_run
                    for cell in (prepare, train, validate, finish):
                        exec(cell, state)
                    scripts = [name for name, _ in calls]
                    self.assertEqual("v31_train.py" in scripts, not restore)
                    self.assertEqual("v31_prepare.py" in scripts, not restore)
                    validation = calls[scripts.index("v31_validate.py")][1]
                    self.assertEqual("--limit" in validation, mode == "pilot")
                    self.assertEqual(state["train_pages"], 30 if mode == "pilot" else 2000)
                    self.assertEqual(state["epochs"], 1 if mode == "pilot" else 3)
                    self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
