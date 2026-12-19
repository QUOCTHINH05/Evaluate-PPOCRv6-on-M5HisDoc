import csv
import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import prepare_data
from evaluate_ar import (check_order_only, comparison, evaluate, normalize, read_label, read_predictions,
                         score_page, verify_metadata)
from predict import extract_regions, transcribe


class TestScores(unittest.TestCase):
    def test_guideline_and_edit_directions(self):
        self.assertEqual(score_page("甲乙丙", "甲丁丙")["s"], 1)
        self.assertEqual(score_page("甲乙丙", "甲丙")["d"], 1)
        self.assertEqual(score_page("甲乙丙", "甲字乙丙")["i"], 1)
        gt = "".join(chr(0x4E00 + i) for i in range(100))
        text = "XYZ" + gt[3:20] + gt[22:] + "!"
        self.assertEqual(score_page(gt, text), dict(n=100, s=3, d=2, i=1, ar=94.0))

    def test_only_whitespace_removed(self):
        self.assertEqual(normalize("\u3000甲 \r\n 異\t。"), "甲異。")
        self.assertEqual(score_page("祖", "祖")["ar"], 0.0)
        self.assertEqual(score_page("異", "異")["n"], 1)
        self.assertLess(score_page("乙甲", "甲乙")["ar"], 100)

    def test_empty_and_negative(self):
        self.assertEqual(score_page("甲乙", "")["ar"], 0.0)
        self.assertEqual(score_page("甲", "甲乙丙")["ar"], -100.0)
        with self.assertRaises(ValueError):
            score_page("\n\t", "甲")

    def test_macro_not_pooled(self):
        rows = [{"baseline_ar": 0, "proposed_ar": 60, "n": 1},
                {"baseline_ar": 100, "proposed_ar": 80, "n": 1000}]
        table = comparison(rows, "val")
        self.assertEqual(len(table), 2)
        self.assertAlmostEqual(float(table[0]["ar_percent"]), 50)
        self.assertAlmostEqual(float(table[1]["delta_pp"]), 20)
        with self.assertRaises(ValueError):
            comparison(rows, "test")
        self.assertEqual(comparison(rows * 500, "test")[2]["ar_percent"], "94.38")


class TestFiles(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_order_variable_polygon_and_malformed_gt(self):
        path = self.folder / "a.txt"
        path.write_text("0,0,1,0,1,1,0,1,乙\n10,0,11,0,11,1,10,1,10,2,甲\n",
                        encoding="utf-8-sig")
        self.assertEqual(read_label(path), "乙\n甲")
        for line in ("", "0,1,甲", "0,0,0,0,0,0,0,nan,甲", "0,0,1,0,1,1,0,1,甲,乙"):
            path.write_text(line, encoding="utf-8")
            with self.assertRaises(ValueError):
                read_label(path)

    def test_prediction_id_checks_and_empty_text(self):
        path = self.folder / "p.jsonl"
        valid = {"page_id": "a", "text": ""}
        path.write_text(json.dumps(valid), encoding="utf-8")
        self.assertEqual(read_predictions(path, ["a"]), {"a": ""})
        for rows in ([], [valid, valid], [{"page_id": "b", "text": "a"}],
                     [valid, {"page_id": "b", "text": ""}], [{"page_id": "a", "text": None}]):
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_predictions(path, ["a"])

    def test_split_selection(self):
        with self.assertRaises(ValueError):
            prepare_data.selection(self.folder, "test", 999)
        for split in prepare_data.SIZES:
            path = self.folder / f"split_{split}.txt"
            path.write_bytes((prepare_data.PROJECT / "01_data" / f"{split}_ids.txt").read_bytes())
        ids, output = prepare_data.selection(self.folder, "test", None)
        self.assertEqual(len(set(ids)), 1000)
        self.assertEqual(output, prepare_data.PROJECT)
        val, output = prepare_data.selection(self.folder, "val", 5)
        self.assertEqual(len(val), 5)
        self.assertNotEqual(output, prepare_data.PROJECT)
        (self.folder / "split_val.txt").write_text(prepare_data.id_text(ids), encoding="utf-8")
        with self.assertRaises(ValueError):
            prepare_data.read_splits(self.folder)

    def test_end_to_end_without_ocr(self):
        for page, label in (("a", "甲乙丙丁"), ("b", "文")):
            (self.folder / f"{page}.txt").write_text(f"0,0,1,0,1,1,0,1,{label}\n", encoding="utf-8")
        predictions = {"baseline": {"b": "", "a": "甲乙丙丁"},
                       "proposed": {"a": "甲乙丙丁", "b": "文"}}
        evaluate(["a", "b"], self.folder, predictions, "val", self.folder)
        with (self.folder / "comparison.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(float(rows[0]["ar_percent"]), 50)
        self.assertEqual(float(rows[1]["ar_percent"]), 100)

    def test_tamper_detection(self):
        paths = {}
        for method in ("baseline", "proposed"):
            path = self.folder / f"{method}.jsonl"
            paths[method] = path
            path.write_text("{}\n", encoding="utf-8")
            path.with_suffix(".meta.json").write_text(json.dumps({
                "method": method, "split": "val", "predictions_sha256": "wrong"
            }), encoding="utf-8")
        with self.assertRaises(ValueError):
            verify_metadata(paths, "val")


class TestPredictions(unittest.TestCase):
    def test_multiset_check(self):
        results = {"baseline": {"a": "甲乙甲"}, "proposed": {"a": "甲甲\n乙"}}
        check_order_only(results)
        results["proposed"]["a"] = "乙甲乙"
        with self.assertRaises(ValueError):
            check_order_only(results)

    def test_preserve_text_and_native_order(self):
        data = {"rec_texts": ["丁戊", "甲乙丙"], "rec_polys": [
            [[1, 1], [5, 1], [5, 51], [1, 51]],
            [[10, 1], [15, 1], [15, 51], [10, 51]]]}
        regions = extract_regions({"res": data})
        baseline = transcribe(regions, "baseline", {})
        proposed = transcribe(regions, "proposed", {})
        self.assertEqual(baseline, "丁戊\n甲乙丙")
        self.assertEqual(proposed, "甲乙丙\n丁戊")
        self.assertEqual(Counter(baseline), Counter(proposed))

    def test_empty_page_and_failed_api_are_different(self):
        regions = extract_regions({"rec_texts": [], "rec_polys": []})
        self.assertEqual(transcribe(regions, "proposed", {}), "")
        with self.assertRaises(ValueError):
            extract_regions({"rec_texts": ["甲"], "rec_polys": []})
        with self.assertRaises(KeyError):
            extract_regions({})


if __name__ == "__main__":
    unittest.main()
