"""Kiểm tra giao thức của lần so sánh cuối, không cần GPU hoặc ảnh M5HisDoc."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_ar import write_csv
from final_predict import FILES, check_export, run
from final_score import check_tables, load_predictions, score
from predict import CONFIGS, digest, read_json, write_json
from prepare_data import PROJECT


class FinalTest(unittest.TestCase):
    def test_three_methods_macro_and_no_filter_on_labels(self):
        pages = ["p", "q"]
        texts = {"baseline": {"p": "乙甲", "q": ""}, "proposed": {"p": "甲乙", "q": ""},
                 "r2": {"p": "甲 乙", "q": "字"}}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for p, gt in zip(pages, ["甲#乙", "字"]):
                (root / f"{p}.txt").write_text(f"0,0,1,0,1,1,0,1,{gt}\n", encoding="utf-8")
            result = score(pages, root, texts, "val")
            self.assertEqual(result["per_page.csv"][0]["r2_d"], 1)
            self.assertEqual(result["comparison.csv"][2]["ar_percent"], "83.333333")
            self.assertEqual(result["per_page.csv"][1]["proposed_ar"], 0)
            for name, rows in result.items():
                write_csv(root / name, rows)
            check_tables(root, result)
            result["per_page.csv"][0]["r2_s"] += 1
            with self.assertRaises(ValueError):
                check_tables(root, result)
            with self.assertRaises(ValueError):
                score(pages, root, texts, "test")

    def test_same_page_filter_only_r2_and_reject_mismatched_images(self):
        ids = ["image_1000"]
        models = CONFIGS.parent / "models/r2"
        meta = read_json(PROJECT / "03_predictions/validation/v33_r2.meta.json")
        settings = {k: meta[k] for k in ("order", "ocr", "checkpoints_sha256", "versions",
                                         "r2_export", "r2_lock_sha256")}
        texts = {"native": {ids[0]: "#甲"}, "v2": {ids[0]: "甲#"}, "v31": {ids[0]: "#乙＃"}}
        with TemporaryDirectory() as temp, patch("final_predict.selection", return_value=(ids, None)), \
                patch("final_predict.image_paths", return_value={}), \
                patch("final_predict.settings_for", return_value=settings), \
                patch("final_predict.predict_pages", return_value=(texts, "input")):
            root = Path(temp)
            run(root, "val", 1, models, "gpu:0", root)
            folder = root / "03_predictions"
            result = load_predictions(folder, ids, "val")
            self.assertEqual([result[k][ids[0]] for k in FILES], ["#甲", "甲#", "乙＃"])
            path = (folder / FILES["r2"]).with_suffix(".meta.json")
            info = read_json(path)
            write_json(path, dict(info, paired_outputs_sha256={}))
            with self.assertRaises(ValueError):
                load_predictions(folder, ids, "val")
            write_json(path, dict(info, input_sha256="other"))
            with self.assertRaises(ValueError):
                load_predictions(folder, ids, "val")

    def test_paired_test_reproduces_original_kaggle_outputs(self):
        folder = PROJECT / "03_predictions"
        ids = (PROJECT / "01_data/test_ids.txt").read_text(encoding="utf-8").splitlines()
        paired = read_json((folder / FILES["r2"]).with_suffix(".meta.json"))["paired_outputs_sha256"]
        self.assertEqual(paired, {k: digest(folder / file) for k, file in FILES.items()})
        self.assertEqual(len(load_predictions(folder, ids, "test")["r2"]), 1000)

    def test_frozen_export_and_validation(self):
        lock = check_export(CONFIGS.parent / "models/r2")
        self.assertTrue(lock["validation_selection"]["passes_dev"])
        self.assertEqual(lock["validation_selection"]["selected"], "R2")
        self.assertGreater(lock["check_gain_pp"], 0)
        folder = PROJECT / "03_predictions/validation"
        self.assertEqual(digest(folder / FILES["r2"]), lock["val_prediction_sha256"])
        ids = (PROJECT / "01_data/val_ids.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(load_predictions(folder, ids, "val")["r2"]), 1000)
