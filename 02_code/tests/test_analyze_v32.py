"""Kiểm tra hậu xử lý B2, thống kê ghép cặp và cấu hình trước test."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyze_v32 import candidate, paired, suppress_hash
from evaluate_ar import score_page


class TestValidationAnalysis(unittest.TestCase):
    def test_suppress_only_ascii_hash(self):
        self.assertEqual(suppress_hash(" #𭃄###\n＃甲 #"), " 𭃄\n＃甲 ")
        self.assertEqual(suppress_hash("###"), "")
        self.assertEqual(suppress_hash(""), "")
        self.assertEqual(score_page("甲#乙", suppress_hash("甲#乙"))["d"], 1)
        self.assertEqual(score_page("甲乙", suppress_hash("甲#乙"))["ar"], 100)

    def test_paired_bootstrap_preserves_sign_and_ties(self):
        same = paired([2.5, 2.5])
        self.assertEqual(same["ci95_pp"], [2.5, 2.5])
        summary = paired([-1, 0, 2, 3])
        self.assertEqual((summary["better"], summary["equal"], summary["worse"]), (2, 1, 1))
        self.assertEqual(summary["delta_pp"], 1)
        self.assertEqual(summary, paired([-1, 0, 2, 3]))

    def test_candidate_uses_selected_checkpoint_and_native_baseline(self):
        fixture = dict(selected="B2", exports={"B1": "first", "B2": "second"},
                       v32_dictionary_sha256="hash", v32_dictionary_size=19170, checkpoints_sha256={},
                       order={"algorithm": "aligned_graph"}, ocr={}, versions={}, rapidfuzz="3.14.3",
                       files_sha256={"v32.jsonl": "before"})
        config = candidate(fixture)
        self.assertEqual(config["checkpoint"], "second")
        self.assertEqual(config["export_relative_to_v32"], "B/export_2")
        self.assertEqual(config["baseline_order"], "native")
        self.assertEqual(config["postprocess_proposed"]["remove"], ["#"])
        self.assertEqual(config["status"], "validation_candidate")
