"""Kiểm tra gói V3.1 trên dữ liệu giả lập, không cần Paddle."""

import sys
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import v31_bundle as b
from predict import digest, read_json, write_json


class TestBundle(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name) / "work"
        self.output = Path(tmp.name) / "result.zip"
        self.folder = self.work / "validation/val_1"
        manifest = self.work / "data/manifest.json"
        write_json(manifest, {"version": "V3.1", "alphabet_sha256": "original",
                              "prepare_sha256": b.text_hash(b.CODE / "v31_prepare.py")})
        spec = {"version": "V3.1", "revision": b.REVISION, "weights_sha256": b.WEIGHTS_SHA256,
                "manifest_sha256": digest(manifest), "alphabet_sha256": "original",
                "trainer_sha256": b.text_hash(b.CODE / "v31_train.py")}
        checkpoint = self.work / "training/epoch_01.pdparams"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"trained")
        best = {"epoch": 1, "checkpoint": checkpoint.name, "sha256": digest(checkpoint), "dev_line_ar": 80}
        self.summary = self.work / "training/summary.json"
        export = {"best_sha256": best["sha256"], "files": self.make_files(self.work / "export", b.EXPORT)}
        write_json(self.work / "export/source.json", export)
        write_json(self.summary, {"best": best, "spec": spec, "export": export,
                                  "history": [{"epoch": 0, "dev_line_ar": 83}, best]})
        lock = b.verify_code()
        self.meta = self.folder / "metadata.json"
        write_json(self.meta, {
            "split": "val", "n_pages": 1, "v31_export_sha256": export["files"],
            "dictionary_sha256": "original", "order": lock["order"],
            "checkpoints_sha256": lock["checkpoints_sha256"], "v2_lock_sha256": b.text_hash(b.LOCK),
            "validator_sha256": b.text_hash(b.CODE / "v31_validate.py"),
            "files_sha256": self.make_files(self.folder, b.RESULTS),
        })

    @staticmethod
    def make_files(root, names):
        root.mkdir(parents=True)
        for name in names:
            (root / name).write_bytes(name.encode())
        return {f: digest(root / f) for f in names}

    def test_exact_allowlist(self):
        for file in ("data/train.txt", "data/val.txt", "data/crop.jpg", "training/latest.pd",
                     "training/epoch_02.pdparams", "validation/val_1/examples.jsonl"):
            (self.work / file).write_bytes(b"exclude")
        b.bundle(self.work, self.output, limit=1)
        with zipfile.ZipFile(self.output) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(set(z.namelist()), {
                "data/manifest.json", "training/summary.json", "training/epoch_01.pdparams",
                "export/source.json", *(f"export/{f}" for f in b.EXPORT),
                "validation/val_1/metadata.json", *(f"validation/val_1/{f}" for f in b.RESULTS),
                *(f"02_code/{f}" for f in b.source_files()),
            })
            self.assertTrue(all(not name.endswith(".ipynb") for name in z.namelist()))
            self.assertEqual(z.read("02_code/v31_validate.py"), (b.CODE / "v31_validate.py").read_bytes())

    def test_training_only(self):
        self.meta.write_bytes(b"unused")
        b.bundle(self.work, self.output, training_only=True)
        with zipfile.ZipFile(self.output) as z:
            self.assertFalse(any(f.startswith("validation/") for f in z.namelist()))
            self.assertEqual(z.read("training/epoch_01.pdparams"), b"trained")

    def test_reject_changed_bytes_and_keep_previous_result(self):
        self.output.write_bytes(b"previous")
        for file in ("training/epoch_01.pdparams", "export/inference.pdiparams",
                     "validation/val_1/v31.jsonl", "validation/val_1/comparison.csv"):
            with self.subTest(file=file):
                path = self.work / file
                original = path.read_bytes()
                path.write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    b.bundle(self.work, self.output, limit=1)
                self.assertEqual(self.output.read_bytes(), b"previous")
                path.write_bytes(original)

    def test_reject_unrelated_validation_or_unsafe_paths(self):
        metadata = read_json(self.meta)
        metadata["v31_export_sha256"]["inference.pdiparams"] = "different"
        write_json(self.meta, metadata)
        with self.assertRaisesRegex(ValueError, "validation"):
            b.bundle(self.work, self.output, limit=1)
        summary = read_json(self.summary)
        summary["history"][1]["checkpoint"] = summary["best"]["checkpoint"] = "../data/train.txt"
        write_json(self.summary, summary)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            b.bundle(self.work, self.output, training_only=True)
        self.assertFalse(self.output.exists())
