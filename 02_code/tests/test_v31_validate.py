"""Các phép kiểm tra V3.1 chạy không cần GPU, Paddle hay dữ liệu M5HisDoc."""

import csv
import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import v31_validate as v


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


class FakePage(dict):
    @property
    def json(self):
        return {"res": self}


class TestV31Validate(unittest.TestCase):
    def test_same_detection_sorted_crops_and_zero_score(self):
        boxes = [[[x, 1], [x+5, 1], [x+5, 51], [x, 51]] for x in (1, 20)]
        page = FakePage(rec_polys=boxes, dt_polys=boxes, rec_texts=["乙", "甲"],
                        doc_preprocessor_res={"output_img": "image"})
        pair = v.PairedOCR.__new__(v.PairedOCR)
        pair.order = v.verify_code()["order"]
        pair.original, pair.tuned = Mock(), Mock()
        pair.batch_size = 6
        pair.checked = False
        pair.original.predict.return_value = [page]
        a, b = SimpleNamespace(shape=(10, 40)), SimpleNamespace(shape=(10, 20))
        pair.crop = Mock(return_value=[a, b])
        parity = pair.original.paddlex_pipeline.text_rec_model.predict
        parity.return_value = [{"rec_text": "甲", "rec_score": 0}, {"rec_text": "乙", "rec_score": 1}]
        pair.tuned.predict.return_value = [{"rec_text": "丁", "rec_score": 1},
                                           {"rec_text": "丙", "rec_score": 0}]
        self.assertEqual(pair(Path("sample")), {"native": "乙\n甲", "v2": "甲\n乙", "v31": "丁\n丙"})
        pair.original.predict.assert_called_once()
        pair.crop.assert_called_once_with("image", boxes)
        for fn in (parity, pair.tuned.predict):
            fn.assert_called_once_with(input=[b, a], batch_size=6)
        # Một trang không có vùng vẫn phải có đủ ba bản chép rỗng.
        page.update(rec_polys=[], dt_polys=[], rec_texts=[])
        self.assertEqual(pair(Path("empty")), dict.fromkeys(v.METHODS, ""))
        pair.tuned.predict.assert_called_once()

    def test_reject_bad_export_and_checkpoint(self):
        lock = v.verify_code()
        base = {k: lock[k] for k in ("versions", "ocr", "checkpoints_sha256")}
        rec = lock["ocr"]["text_recognition_model_name"]
        with (TemporaryDirectory() as d, patch.dict(os.environ, PADDLE_PDX_CACHE_HOME=d),
              patch.object(v, "get_settings", return_value=base),
              patch.object(v, "recognizer_config", side_effect=[["甲", "乙"], ["乙", "甲"]])):
            for name in base["checkpoints_sha256"][rec]:
                (Path(d) / name).write_bytes(b"export")
            with self.assertRaisesRegex(ValueError, "Từ điển"):
                v.settings_for("gpu:0", Path(d))
            expected = lock["checkpoints_sha256"][rec]["inference.pdiparams"]
            with patch.object(v, "digest", return_value=expected), self.assertRaisesRegex(ValueError, "trọng số gốc"):
                v.settings_for("gpu:0", Path(d))
            base["checkpoints_sha256"] = {}
            with self.assertRaisesRegex(ValueError, "Checkpoint"):
                v.settings_for("gpu:0", Path(d))

    def test_run_cache_and_page_macro(self):
        ids = ["image_1000", "image_1001"]
        with (TemporaryDirectory() as d, redirect_stdout(StringIO()),
              patch.object(v, "read_splits", return_value={"val": ids, "test": ["test"]}),
              patch.object(v, "settings_for", return_value={"export": "A"}) as settings,
              patch.object(v, "PairedOCR") as engine):
            root = Path(d)
            folder = root / "M5HisDoc_regular"
            for subdir in ("images", "label_textline"):
                (folder / subdir).mkdir(parents=True)
            for i, page in enumerate(ids):
                (folder / f"images/{page}.jpg").write_bytes(bytes([i]))
                (folder / f"label_textline/{page}.txt").write_text(
                    "0,0,1,0,1,1,0,1," + ["甲", "乙丙丁"][i], encoding="utf-8")

            def predict(path):
                return ({"native": "子", "v2": "子", "v31": "甲"} if path.stem == ids[0]
                        else dict.fromkeys(v.METHODS, ""))

            engine.return_value.side_effect = predict
            args = (root, root / "work", "cpu", root / "export")
            for limit in (0, -1, 1001):
                with self.assertRaises(ValueError):
                    v.validate(*args, limit=limit)
            v.validate(*args, limit=1)
            out = v.validate(*args, limit=2)
            self.assertEqual(engine.return_value.call_count, 2)
            self.assertEqual(out, root / "work/validation/val_2")
            rows = read_rows(out / "comparison.csv")
            self.assertEqual([r["method"] for r in rows], list(v.METHODS))
            self.assertEqual(rows[2]["ar_percent"], "50.000000")
            self.assertEqual(rows[2]["delta_vs_v2_pp"], "+50.000000")
            self.assertEqual(rows[2]["better"], "1")
            self.assertEqual(rows[2]["equal"], "1")
            self.assertEqual(read_rows(out / "per_page.csv")[1]["v31_d"], "3")
            meta = v.read_json(out / "metadata.json")
            self.assertEqual(meta["split"], "val")
            for name, checksum in meta["files_sha256"].items():
                self.assertEqual(v.digest(out / name), checksum)
            # Thay checkpoint hoặc ảnh đầu vào phải vô hiệu hóa các mục cache liên quan.
            settings.return_value = {"export": "B"}
            v.validate(*args, limit=2)
            self.assertEqual(engine.return_value.call_count, 4)
            (folder / f"images/{ids[0]}.jpg").write_bytes(b"new")
            v.validate(*args, limit=2)
            self.assertEqual(engine.return_value.call_count, 5)

    def test_dev_and_check_are_separate(self):
        ids = [f"image_{i}" for i in range(1000)]
        predictions = {m: dict.fromkeys(ids, "甲") for m in v.METHODS}
        predictions["v31"].update(dict.fromkeys(ids[800:], "乙"))
        with TemporaryDirectory() as d, patch.object(v, "read_label", return_value="甲"), redirect_stdout(StringIO()):
            v.score_pages(ids, Path(d), predictions, Path(d))
            rows = read_rows(Path(d) / "comparison.csv")
            scores = {x["split"]: float(x["ar_percent"]) for x in rows if x["method"] == "v31"}
            self.assertEqual(scores, {"val": 80, "dev_800": 100, "check_200": 0})
