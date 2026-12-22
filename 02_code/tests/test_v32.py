"""Thử V3.2 trên dữ liệu nhỏ. Kiểm tra notebook mà không cần kết nối Kaggle."""
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

import v32_bundle as bundle
import v32_prepare as prep
from v31_train import decode, encode
from v32_train import HEADS, choose_donors, draw, expand, novel_metrics
from v32_validate import comparison, select


class TestVocabulary(unittest.TestCase):
    def test_prune_after_line_filter(self):
        # 丙 ban đầu có 2, mất một mẫu do độ dài. Bỏ 丙 làm 乙 chỉ còn một mẫu.
        rows = ["甲乙", "乙丙", "丙"+"甲"*23, "甲𠰥", "𠰥", "丁"]
        result = prep.extensions(rows, {"甲"}, minimum=2)
        self.assertEqual(result, [{"character": "𠰥", "unicode_codepoint": "U+20C25",
                                   "train_total": 2, "train_usable": 2}])

    def test_anchor_hash(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pdparams"
            path.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "epoch_02"):
                prep.stage_checkpoint(path, Path(tmp))

    def test_all_old_classes_kept_and_argmax(self):
        old, new = ["甲", "乙"], ["𭃄", "𬼘"]
        rng = np.random.default_rng(14)
        params = {"backbone": np.array([3])}
        for k, (axis, leading, trailing) in HEADS.items():
            shape = [] if k.endswith("bias") else [7]
            shape.insert(axis, len(old)+leading+trailing)
            params[k] = rng.normal(size=shape).astype(np.float32)
        params["head.ctc_head.fc.bias"] -= 100
        out = expand(params, old, new, {"𭃄": "乙"}, 14)
        self.assertIs(out["backbone"], params["backbone"])
        for k, (axis, leading, trailing) in HEADS.items():
            before = np.moveaxis(params[k], axis, 0)
            after = np.moveaxis(out[k], axis, 0)
            self.assertEqual(len(after), len(before)+2)
            np.testing.assert_array_equal(after[:-trailing-2], before[:-trailing])
            np.testing.assert_array_equal(after[-trailing:], before[-trailing:])
        x = rng.normal(size=(128, 7))

        def argmax(p):
            return np.argmax(x @ p["head.ctc_head.fc.weight"] + p["head.ctc_head.fc.bias"], 1)

        previous = argmax(params)
        np.testing.assert_array_equal(argmax(out), np.where(previous == 3, 5, previous))
        with self.assertRaises(ValueError):
            expand(params, old, ["乙"], {}, 0)

    def test_auxiliary_and_ctc_codes(self):
        chars = ["甲", "𭃄", " "]
        ctc, nrtr = encode("𭃄𭃄甲", {c: i+1 for i, c in enumerate(chars)})
        self.assertEqual(ctc[:3], [2, 2, 1])
        self.assertEqual(nrtr[:5], [2, 5, 5, 4, 3])
        self.assertEqual(decode([2, 2, 0, 2, 1, 3], chars), "𭃄𭃄甲")

    def test_donors_and_novel_precision(self):
        pairs = [("𭃄甲", "切甲"), ("𭃄乙", "切乙"), ("𬼘", "此")]
        self.assertEqual(choose_donors(pairs, set("𭃄𬼘")), {"𭃄": "切"})
        metric = novel_metrics([("甲𭃄", "𭃄𭃄"), ("𬼘", "")], set("𭃄𬼘"))
        self.assertEqual((metric["new_recall"], metric["new_precision"]), (50, 50))

    def test_balanced_budget(self):
        values = draw([1, 2, 3], 8, 14)
        self.assertEqual(len(values), 8)
        self.assertEqual(set(values[:3]), {1, 2, 3})
        self.assertEqual(values, draw([1, 2, 3], 8, 14))


class TestValidation(unittest.TestCase):
    def test_select_by_mean_page_ar_and_early_tie(self):
        rows = [dict(n=1, v31_ar=70, A1_ar=69, A2_ar=70, B1_ar=74, B2_ar=70),
                dict(n=1000, v31_ar=70, A1_ar=70, A2_ar=70, B1_ar=68, B2_ar=72)]
        decision = select(rows)
        self.assertEqual(decision["A"]["stage"], 2)
        self.assertEqual(decision["B"]["stage"], 1)
        self.assertTrue(decision["passes_dev"])
        rows[0]["A2_ar"] = 73
        self.assertFalse(select(rows)["passes_dev"])

    def test_compare_relative_to_anchor(self):
        rows = [dict(v31_ar=70, v2_ar=50, v32_ar=ar, v32_s=3, v32_d=1, v32_i=2)
                for ar in (65, 70, 81)]
        item, = comparison(rows, ["v32"], "dev")
        self.assertEqual(item["delta_vs_v31_pp"], "+2.000000")
        self.assertEqual(item["delta_vs_v2_pp"], "+22.000000")
        self.assertEqual([item[k] for k in ["better", "equal", "worse", "i"]], [1, 1, 1, 6])

    def test_allowlist(self):
        paths = bundle.training_paths()
        self.assertEqual(len(paths), len(set(paths)))
        for name in ("B/summary.json", "A/export_1/inference.yml", "B/stage_2.pdparams"):
            self.assertIn(name, paths)
        for name in ("data/train.txt", "B/latest.pd", "02_code/v32_train.py", "B/stage_3.pdparams"):
            self.assertNotIn(name, paths)


class TestNotebook(unittest.TestCase):
    def test_embedded_sources_and_flow(self):
        from make_v32_notebook import DEST, build_notebook
        book = json.loads(DEST.read_text(encoding="utf-8"))
        cells = [c for c in build_notebook().cells if c.cell_type == "code"]
        self.assertEqual([c.source for c in cells],
                         ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"])
        config, unpack, gpu, prepare, a, b, validate, finish = [c.source for c in cells]
        self.assertIn("venv", gpu)
        self.assertIn("check_freeze.py", gpu)
        for mode in ("pilot", "full"):
            for restore in (True, False):
                with self.subTest(mode=mode, restore=restore), TemporaryDirectory() as tmp, \
                        redirect_stdout(io.StringIO()):
                    root = Path(tmp)
                    for name in ["split_train.txt", "split_val.txt", "split_test.txt",
                                 "epoch_02.pdparams", "backup.zip"]:
                        (root / name).touch()
                    for name in ["images", "label_textline"]:
                        (root / "M5HisDoc_regular" / name).mkdir(parents=True)
                    code = config.replace("/kaggle/input", root.as_posix()).replace(
                        "/tmp/sn14_v32", root.as_posix()).replace("/kaggle/working", root.as_posix())
                    code = code.replace('MODE = "pilot"', f'MODE = "{mode}"')
                    if restore:
                        code = code.replace("RESTORE = None", f"RESTORE = {str(root / 'backup.zip')!r}")
                    state = {}
                    exec(code, state)
                    exec(unpack, state)
                    for name in bundle.source_files():
                        self.assertEqual((root/"02_code"/name).read_text(encoding="utf-8"),
                                         (CODE/name).read_text(encoding="utf-8"))
                    work = state["WORK"]
                    self.assertEqual(state["STAGE_STEPS"], 64 if mode == "pilot" else 2700)
                    calls = []

                    def run(script, *args):
                        calls.append((script, args))
                        if script == "v32_prepare.py" or "--restore" in args:
                            (work/"data").mkdir(parents=True)
                            (work/"data/manifest.json").write_text(
                                '{"control_lines":2,"train":{"kept":3},"val":{"kept":2}}')
                            for branch in ("A", "B"):
                                (work/branch).mkdir()
                                (work/branch/"summary.json").write_text('{"history":[]}')
                        if script == "v32_validate.py":
                            result = work / "validation"
                            result.mkdir()
                            for n in ("dev_candidates.csv", "comparison.csv"):
                                (result/n).write_text("method\n")
                            (result/"metadata.json").write_text('{"selected":"B2","recommendation":"v32"}')
                        if "--output" in args:
                            args[args.index("--output")+1].touch()

                    state["run"] = run
                    for cell in (prepare, a, b, validate, finish):
                        exec(cell, state)
                    self.assertEqual([args[args.index("--branch")+1] for name, args in calls
                                      if name == "v32_train.py"], [] if restore else ["A", "B"])
                    self.assertEqual([n for n, _ in calls][-2:], ["v32_validate.py", "v32_bundle.py"])
                    self.assertTrue(state["OUT"].is_file())
                    self.assertFalse(any("--split" in args for _, args in calls))
