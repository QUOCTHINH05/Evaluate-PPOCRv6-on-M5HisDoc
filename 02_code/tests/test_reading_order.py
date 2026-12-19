import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reading_order import order_indices


def box(x, y, w=10, h=50):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


class ReadingOrderTests(unittest.TestCase):
    def test_empty_and_single(self):
        self.assertEqual(order_indices([]), [])
        self.assertEqual(order_indices([box(0, 0)]), [0])

    def test_right_to_left_and_top_to_bottom(self):
        polygons = [box(0, 0), box(32, 80), box(2, 80), box(30, 0)]
        self.assertEqual(order_indices(polygons), [3, 1, 0, 2])
        self.assertEqual(order_indices(polygons, column_tolerance=0), [1, 3, 2, 0])

    def test_horizontal_or_ambiguous_page_keeps_native_order(self):
        polygons = [box(0, 0), box(60, 0), box(0, 80, 100, 10)]
        self.assertEqual(order_indices(polygons), [0, 1, 2])
        self.assertEqual(order_indices(polygons, min_vertical_share=0.5), [1, 0, 2])
        self.assertEqual(order_indices([box(0, 80, 90, 10), box(0, 0, 90, 10)]), [0, 1])

    def test_weight_by_area_and_anchor_horizontal_title(self):
        # Một cột dài chiếm phần lớn diện tích dù có nhiều ô một chữ.
        polygons = [box(5, 0, 40, 7), box(0, 60, 10, 10), box(1, 30, 10, 10),
                    box(30, 30, 10, 120), box(0, 100, 10, 10)]
        self.assertEqual(order_indices(polygons), [0, 3, 2, 1, 4])

    def test_column_does_not_drift_across_neighbors(self):
        polygons = [box(0, 0), box(5, 60), box(10, 120)]
        self.assertEqual(order_indices(polygons), [1, 2, 0])

    def test_equal_top_in_one_column_respects_original_indices(self):
        self.assertEqual(order_indices([box(0, 0), box(2, 0)]), [0, 1])

    def test_separate_stacked_groups_of_columns(self):
        polys = [box(x, y) for y in [0, 70] for x in [0, 20, 40]]
        self.assertEqual(order_indices(polys), [2, 5, 1, 4, 0, 3])
        self.assertEqual(order_indices(polys, band_gap_factor=1), [2, 1, 0, 5, 4, 3])
        self.assertEqual(order_indices(polys, band_gap_factor=3), order_indices(polys))
        with self.assertRaises(ValueError):
            order_indices([], band_gap_factor=0)

    def test_thresholds(self):
        for kwargs in ({"min_vertical_share": 1.1}, {"vertical_ratio": 1},
                       {"column_tolerance": -0.1}, {"column_tolerance": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                order_indices([], **kwargs)


if __name__ == "__main__":
    unittest.main()
