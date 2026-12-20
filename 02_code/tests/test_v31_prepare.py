"""Kiểm tra bước cắt dòng V3.1 bằng ảnh tổng hợp, không tải trọng số hoặc đọc test."""
import io
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HAS_OPENCV = find_spec("cv2") and find_spec("numpy")
if HAS_OPENCV:
    import cv2
    import numpy as np

    import v31_prepare as prep


@unittest.skipUnless(HAS_OPENCV, "Cần OpenCV và NumPy cho bước cắt dòng")
class TestDataPrep(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "work"
        self.dictionary = self.root / prep.DICT_PATH
        self.dictionary.parent.mkdir(parents=True)
        self.dictionary.write_bytes("甲\r\n乙\r\n異\r\n".encode())
        self.folder = self.root / "M5HisDoc_regular"
        (self.folder / "images").mkdir(parents=True)
        (self.folder / "label_textline").mkdir()
        self.enterContext(patch.object(prep, "ALPHABET_SHA256", prep.sha("甲\n乙\n異\n".encode())))
        self.enterContext(patch.object(prep, "read_splits", return_value={
            "train": ["image_0"], "val": ["image_1", "image_2", "unused"], "test": ["test"]}))
        self.enterContext(redirect_stdout(io.StringIO()))

    def write_page(self, page, texts):
        pic = np.full((80, 45, 3), 190, np.uint8)
        (self.folder / "images" / f"{page}.jpg").write_bytes(cv2.imencode(".jpg", pic)[1])
        (self.folder / "label_textline" / f"{page}.txt").write_text(
            "".join(f"3,5,20,5,20,60,3,60,{text}\n" for text in texts), encoding="utf-8")

    def run_prepare(self, **kwargs):
        return prep.prepare(self.root, self.root, self.out, train_pages=1, val_pages=2, **kwargs)

    def test_dictionary_order_and_limits(self):
        alphabet, digest = prep.read_dictionary(self.root)
        self.assertEqual(alphabet, set("甲乙異"))
        self.assertEqual(digest, prep.sha(self.dictionary.read_bytes()))
        self.assertIsNone(prep.label_error("甲乙"*11+"甲", alphabet, 23))
        self.assertEqual(prep.label_error("甲乙"*12, alphabet, 23), "too_long")
        self.assertEqual(prep.label_error("甲"*21, alphabet, 23), "ctc_overflow")
        self.assertEqual(prep.label_error("甲丙", alphabet, 23), "oov")
        self.dictionary.write_bytes("乙\n甲\n異\n".encode())
        with self.assertRaisesRegex(ValueError, "từ điển"):
            prep.read_dictionary(self.root)

    def test_vertical_rotation_and_polygon(self):
        image = np.zeros((90, 35, 3), np.uint8)
        image[:40] = 255
        # Six points, starting at the bottom. Text at the top must end up on the left.
        box = prep.quad("10,70,10,35,10,10,30,10,30,55,30,70")
        patch = prep.crop(image, box)
        self.assertEqual(patch.shape, (20, 60, 3))
        self.assertGreater(patch[:, :15].mean(), patch[:, -15:].mean())
        self.assertIsNone(prep.quad("1,1,1,1,1,1,1,1"))
        with self.assertRaises(ValueError):
            prep.quad("0,1,10,4,nan,6,9,8")

    def test_filter_subsample_and_reuse(self):
        self.write_page("image_0", ["甲  乙", "異", "丙乙", "甲乙"*12, "\u3000"])
        self.write_page("image_1", ["甲", "乙"])
        self.write_page("image_2", ["甲", "乙"])
        meta = self.run_prepare(val_lines=2)
        data = self.out / "data"
        train = (data / "train.txt").read_bytes()
        self.assertEqual(train.decode(), "train/image_0/0001.jpg\t甲乙\ntrain/image_0/0002.jpg\t異\n")
        self.assertEqual(meta["train"]["list_sha256"], prep.sha(train))
        for key in ("oov", "too_long", "empty"):
            self.assertEqual(meta["train"][key], 1)
        self.assertEqual(meta["train"]["kept"], 2)
        self.assertEqual(meta["val"]["subsampled"], 2)
        self.assertEqual(meta["val"]["pages_used"], 2)
        with patch.object(prep, "crop", side_effect=AssertionError("Đã có ảnh dòng")):
            self.assertEqual(meta, self.run_prepare(val_lines=2))
        with self.assertRaisesRegex(ValueError, "work-dir"):
            self.run_prepare(val_lines=3)
        (data / "train/image_0/0001.jpg").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "work-dir"):
            self.run_prepare(val_lines=2)
        self.assertEqual(train, (data / "train.txt").read_bytes())

    def test_no_partial_data_or_reserved_pages(self):
        self.write_page("image_0", ["甲"])
        self.write_page("image_1", ["乙"])
        with self.assertRaises(FileNotFoundError):
            self.run_prepare()
        self.assertFalse((self.out / "data").exists())
        for bad in [{"val_pages": 801}, {"train_pages": 2001}, {"max_length": 24}, {"val_lines": 0}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                prep.prepare(self.root, self.root, self.out, **bad)
