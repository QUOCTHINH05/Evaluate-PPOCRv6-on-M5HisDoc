"""Kiểm tra lấy mẫu, chọn mốc độc lập với check, đóng gói và luồng notebook 07."""
import csv
import io
import json
import sys
import unittest
import zipfile
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

import v33_bundle as pack
import v33_prepare as prep
import v33_validate as val
from v33_train import plan_indices


class TestRareSampling(unittest.TestCase):
    def test_same_budget_and_only_replace_ordinary(self):
        lines = ["𭃄甲"] * 12 + ["甲乙"] * 188
        counts = {"𭃄": 10, "甲": 100, "乙": 101}
        u, base = plan_indices(lines, counts, 100, 14, "U")
        r, rare = plan_indices(lines, counts, 100, 14, "R")
        self.assertEqual((len(u), len(r), len(set(u))), (100, 100, 100))
        self.assertEqual(rare["sampled_rare_lines"], 25)
        self.assertEqual(rare["uniform_rare_lines"], base["sampled_rare_lines"])
        self.assertTrue(all(i == j or (i >= 12 and j < 12) for i, j in zip(u, r)))
        self.assertLessEqual(max(Counter(r).values()), 3)
        self.assertEqual(plan_indices(lines, counts, 100, 14, "R"), (r, rare))

    def test_no_overflow_or_hidden_repetition(self):
        r, info = plan_indices(["乙"] + ["甲"]*99, {"乙": 99}, 80, 14, "R")
        self.assertEqual(info["sampled_rare_lines"], 3)
        self.assertEqual(r.count(0), 3)
        with self.assertRaises(ValueError):
            plan_indices(["乙"], {"乙": 99}, 2, 14, "R")
        with self.assertRaises(ValueError):
            plan_indices(["甲"], {"甲": 100}, 1, 14, "R")

    def test_reject_other_weights_and_archive(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            wrong = root / "A2.pdparams"
            wrong.write_bytes(b"this is not B2")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prep.stage_b2(wrong, root)
            archive = root / "other.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("A/stage_2.pdparams", b"wrong branch")
            with self.assertRaisesRegex(ValueError, "B/stage_2"):
                prep.stage_b2(archive, root)
            self.assertFalse((root / prep.WEIGHT).exists())


class TestValidation(unittest.TestCase):
    @staticmethod
    def rows():
        return [dict(n=1000, added_gt=n, b2_ar=75, U1_ar=75.1, U2_ar=75.6,
                     R1_ar=75.3, R2_ar=75.7) for n in (9, 10, 20, 30)]

    def test_pass_and_protect_old_pages(self):
        rows = self.rows()
        decision = val.select(rows)
        self.assertEqual(decision["low_pages"], 1)
        self.assertEqual(decision["selected"], "R2")
        self.assertTrue(decision["passes_dev"])
        rows[0]["R2_ar"] = 74.7
        rows[3]["R2_ar"] = 80
        result = val.select(rows)
        self.assertFalse(result["candidates"]["R2"]["passed"])
        self.assertEqual(result["selected"], "U2")

    def test_tie_and_missed_threshold(self):
        rows = self.rows()
        for row in rows:
            row.update(R2_ar=75.3, U1_ar=75.3, U2_ar=75.3)
        result = val.select(rows)
        self.assertFalse(result["passes_dev"])
        self.assertEqual(result["selected"], "U1")
        self.assertFalse(val.select(rows[1:])["passes_dev"])

    def test_ascii_filter_only_for_proposals(self):
        raw = {"native": "#甲", "v2": "甲#", "b2_raw": "#甲＃", "R1": "##乙"}
        texts = val.outputs(raw, ["R1"])
        self.assertEqual(texts, dict(native="#甲", v2="甲#", b2_raw="#甲＃", b2="甲＃",
                                    R1_raw="##乙", R1="乙"))
        self.assertEqual(raw["R1"], "##乙")

    def test_dev_only_selection_and_check_isolation(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            labels = root / "M5HisDoc_regular/label_textline"
            labels.mkdir(parents=True)
            ids = [f"image_{i}" for i in range(21)]
            for p in ids[:4]+ids[20:]:
                (labels/f"{p}.txt").write_text("0,0,1,0,1,1,0,1,甲乙\n", encoding="utf-8")
            calls = []

            def fake(pages, paths, names, work, settings, engine, hashes, predictions):
                calls.append((list(pages), names))
                if len(calls) == 2:
                    self.assertTrue((root/"validation/selection.json").is_file())
                for p in pages:
                    raw = dict(native="乙甲", v2="甲乙", b2_raw="甲#")
                    raw.update({k: "甲乙" if k == "R2" and p != ids[20] else "乙" for k in names})
                    predictions[p] = val.outputs(raw, names)
                    hashes.append("hash")

            with patch.object(val, "verify_training", return_value=({"mode": "pilot"}, {})), \
                    patch.object(val, "frequencies", return_value={"丙": 15}), \
                    patch.object(val, "settings_for_trial", return_value={}), \
                    patch.object(val, "read_splits", return_value={"val": ids}), \
                    patch.object(val, "image_paths", return_value={}), patch.object(val, "predict", fake):
                val.validate(root, root, "cpu")
            self.assertEqual(calls, [(ids[:4], pack.MODELS), (ids[20:], ("R2",))])
            with (root/"validation/comparison.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3 * len(pack.FINAL))
            meta = json.loads((root/"validation/metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["provisional"], "pilot")
            self.assertEqual(set(meta["files_sha256"]), set(pack.RESULTS))

    def test_only_selected_artifacts(self):
        for name in pack.MODELS:
            paths = pack.paths(name)
            self.assertIn("validation/dev_predictions.jsonl", paths)
            self.assertEqual([p for p in paths if p.endswith(".pdparams")],
                             [f"{name[0]}/stage_{name[1]}.pdparams"])
            self.assertNotIn("data/train.txt", paths)
            self.assertNotIn("R/latest.pd", paths)
            self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual(len([p for p in pack.paths() if p.endswith(".pdparams")]), 4)
        with self.assertRaises(ValueError):
            pack.paths("../B")


class TestNotebook(unittest.TestCase):
    def test_source_and_command_flow(self):
        from make_v33_notebook import build_notebook, DEST
        notebook = json.loads(DEST.read_text(encoding="utf-8"))
        actual = [c.source for c in build_notebook().cells if c.cell_type == "code"]
        self.assertEqual(actual, ["".join(c["source"]) for c in notebook["cells"]
                                  if c["cell_type"] == "code"])
        config, unpack, gpu, prepare, train_u, train_r, validate, finish = actual
        self.assertIn("def run(", gpu)
        self.assertIn("check_freeze.py", gpu)
        for mode in ("pilot", "full"):
            for source in ("weights", "zip", "restore"):
                with self.subTest(mode=mode, source=source), TemporaryDirectory() as tmp, \
                        redirect_stdout(io.StringIO()):
                    root = Path(tmp)
                    for f in ["split_train.txt", "split_val.txt", "split_test.txt"]:
                        (root / f).touch()
                    for f in ["images", "label_textline"]:
                        (root / "M5HisDoc_regular" / f).mkdir(parents=True)
                    path = root / {"weights": "B/stage_2.pdparams", "zip": "SN14_v32_full.zip",
                                   "restore": "backup.zip"}[source]
                    path.parent.mkdir(exist_ok=True)
                    path.touch()
                    init = config.replace('MODE = "pilot"', f'MODE = "{mode}"')
                    for original in ("/tmp/sn14_v33", "/kaggle/working", "/kaggle/input"):
                        init = init.replace(original, root.as_posix())
                    if source == "restore":
                        init = init.replace("RESTORE = None", f"RESTORE = {str(path)!r}")
                    state = {}
                    exec(init, state)
                    exec(unpack, state)
                    for name in prep.source_files():
                        self.assertEqual((root/"02_code"/name).read_text(encoding="utf-8"),
                                         (CODE/name).read_text(encoding="utf-8"))
                    work, calls = state["WORK"], []
                    self.assertEqual(state["STAGE_STEPS"], 64 if mode == "pilot" else 1350)
                    if source != "restore":
                        self.assertEqual(state["SOURCE"], path.resolve())

                    def run(script, *args):
                        calls.append((script, args))
                        if script == "v33_prepare.py" or "--restore" in args:
                            (work/"data").mkdir(parents=True)
                            (work/"data/manifest.json").write_text('{"train":{"kept":738},"rare_classes":385}')
                            for branch in ("U", "R"):
                                (work/branch).mkdir()
                                (work/branch/"summary.json").write_text(
                                    '{"sampling":{"sampled_rare_lines":1,"samples":4,"max_repeats":1},"history":[]}')
                        if script == "v33_validate.py":
                            folder = work / "validation"
                            folder.mkdir()
                            for name in ("comparison.csv", "dev_candidates.csv"):
                                (folder/name).write_text("method\n")
                            (folder/"metadata.json").write_text(
                                '{"selected":"R2","matches_notebook_06":true,"provisional":"R2"}')
                        if "--output" in args:
                            args[args.index("--output")+1].touch()

                    state["run"] = run
                    for cell in (prepare, train_u, train_r, validate, finish):
                        exec(cell, state)
                    self.assertEqual([args[args.index("--branch")+1] for name, args in calls
                                      if name == "v33_train.py"], [] if source == "restore" else ["U", "R"])
                    self.assertEqual([n for n, _ in calls][-2:], ["v33_validate.py", "v33_bundle.py"])
                    self.assertTrue(state["OUT"].is_file())
                    self.assertFalse(any("--split" in args for _, args in calls))
