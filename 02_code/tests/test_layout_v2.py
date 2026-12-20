import json
import random
import sys
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from check_freeze import CODE, verify_code, verify_engine
from layout_bands import band_finder, split_bands
from layout_columns import order_columns
from reading_order import order_indices
from replay_validation import upper_bound
from validation_cache import open_source


def box(x, y, w=10, h=90):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


class TestLayoutV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = verify_code()["order"]

    def test_empty_and_single(self):
        self.assertEqual(order_indices([], **self.config), [])
        self.assertEqual(order_indices([box(4, 5)], **self.config), [0])

    def test_bands_can_have_no_empty_gap(self):
        ps = [box(x, y, h=100) for y in (0, 100) for x in (0, 20, 40)]
        self.assertEqual(split_bands(ps), [[0, 1, 2], [3, 4, 5]])
        self.assertEqual(order_indices(ps, **self.config), [2, 1, 0, 5, 4, 3])
        self.assertEqual(len(split_bands(ps + [box(60, 0, h=200)])), 2)

    def test_short_page_and_invalid_params(self):
        groups = band_finder([box(x, y, h=40) for y in (0, 40) for x in (0, 20, 40)])
        self.assertEqual(len(groups()), 1)
        self.assertEqual(len(groups(min_height=5, min_spacing=3)), 2)
        self.assertEqual(len(groups()), 1)
        with self.assertRaises(ValueError):
            groups(min_support=1)
        with self.assertRaises(ValueError):
            order_columns([], max_y_overlap=1.1)

    def test_wide_region_precedes_two_notes(self):
        ps = [box(0, 50, w=10), box(10, 50, w=10), box(0, 0, w=20, h=45)]
        self.assertEqual(order_columns(ps), [2, 1, 0])

    def test_scale_and_permutation(self):
        rng = random.Random(14)
        for n in [3, 30, 80]:
            ps = [box(rng.randrange(200), rng.randrange(350), rng.randrange(8, 40),
                      rng.randrange(12, 240)) for _ in range(n)]
            indices = order_indices(ps, **self.config)
            self.assertEqual(sorted(indices), list(range(n)))
            scaled = [[[x*2+30, y*2+5] for x, y in p] for p in ps]
            self.assertEqual(order_indices(scaled, **self.config), indices)

    def test_bounds(self):
        self.assertEqual(upper_bound("甲乙丙", "丙乙甲"), 100)
        self.assertEqual(upper_bound("甲", "甲乙丙"), -100)
        self.assertEqual(upper_bound("甲乙", "甲"), 50)

    def test_engine_mismatch(self):
        lock = verify_code()
        verify_engine(lock, lock)
        wrong = {**lock, "versions": {**lock["versions"], "paddleocr": "0"}}
        with self.assertRaises(ValueError):
            verify_engine(lock, wrong)

    def test_validation_zip_and_directory(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            archive = root / "validation.zip"
            name = "runs/val_all/03_predictions/proposed_method.jsonl"
            prediction = root / name
            prediction.parent.mkdir(parents=True)
            prediction.write_bytes('{"text":"明"}'.encode())
            meta = prediction.with_suffix(".meta.json")
            meta.write_bytes(b'{"split":"val"}')
            with zipfile.ZipFile(archive, "w") as z:
                for file in [prediction, meta]:
                    z.write(file, file.relative_to(root))
            for source in [archive, root]:
                with self.subTest(source=source), open_source(source) as folder:
                    member = folder / name
                    self.assertEqual(member.read_bytes(), prediction.read_bytes())
                    self.assertEqual(member.with_suffix(".meta.json").read_bytes(), meta.read_bytes())
            with self.assertRaises(FileNotFoundError), open_source(root / "missing.zip"):
                self.fail("Nguồn không tồn tại phải bị từ chối")

    def test_notebook_default_off_and_embedded_files(self):
        doc = json.loads((CODE / "notebooks/04_kaggle_test.ipynb").read_text(encoding="utf-8"))
        sources = ["".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code"]
        sandbox = {}
        for source in sources:
            exec(compile(source, "test notebook", "exec"), sandbox)
        self.assertFalse(sandbox["RUN_TEST"])
        self.assertNotIn("DATA", sandbox)
        self.assertNotIn("PY", sandbox)
        with TemporaryDirectory() as d:
            sandbox.update(ROOT=Path(d), RUN_TEST=True)
            for source in sources:
                if source.startswith("if RUN_TEST is True:\n    write_source("):
                    exec(source, sandbox)
            for name in [*verify_code()["files_sha256_lf"], "configs/frozen.json"]:
                self.assertEqual((Path(d)/"02_code"/name).read_bytes(), (CODE/name).read_bytes())
