import unittest
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from src.classification.dataset import DatasetRecord
from src.classification.prediction import DamagePrediction
from src.classification.report import (DAMAGE_LABELS, SEVERITY_LABELS, confusion, confusion_figure,
                                       localizer_table, markdown, per_class)
from src.common.contracts import DamageType, Severity


class ReportTests(unittest.TestCase):
    def test_confusion_rows_are_true_labels(self):
        m = confusion([("a", "a"), ("a", "b"), ("b", "b")], ("a", "b"))
        np.testing.assert_array_equal(m, [[1, 1], [0, 1]])

    def test_per_class_scores(self):
        result = per_class(np.array([[3, 1], [0, 4]]), ("a", "b"))
        self.assertAlmostEqual(result["accuracy"], 7 / 8)
        a, b = result["classes"]
        self.assertAlmostEqual(a["precision"], 1.0)
        self.assertAlmostEqual(a["recall"], 0.75)
        self.assertAlmostEqual(b["precision"], 0.8)
        self.assertEqual((a["support"], b["support"]), (4, 4))

    def test_empty_class_has_zero_scores(self):
        result = per_class(np.array([[2, 0], [0, 0]]), ("a", "b"))
        self.assertEqual(result["classes"][1]["support"], 0)
        self.assertEqual(result["classes"][1]["recall"], 0.0)

    def test_evaluate_uses_the_prediction_labels(self):
        from src.classification import report

        records = [DatasetRecord(Path("x.png"), "1", DamageType.NOISE, Severity.MILD)]
        prediction = DamagePrediction.unlocalized((4, 4), DamageType.SCRATCH, Severity.MILD, 0.5)
        original = report.load_grayscale
        report.load_grayscale = lambda path: np.zeros((4, 4), np.uint8)
        try:
            d, s = report.evaluate(lambda image: prediction, records)
        finally:
            report.load_grayscale = original
        self.assertEqual(d[DAMAGE_LABELS.index("noise"), DAMAGE_LABELS.index("scratch")], 1)
        self.assertEqual(s[SEVERITY_LABELS.index("mild"), SEVERITY_LABELS.index("mild")], 1)

    def test_figure_and_markdown(self):
        m = np.eye(len(DAMAGE_LABELS), dtype=int) * 3
        self.assertIsInstance(confusion_figure(m, DAMAGE_LABELS, "t"), Figure)
        damage = per_class(m, DAMAGE_LABELS)
        severity = per_class(np.eye(4, dtype=int), SEVERITY_LABELS)
        metrics = {"test": {"per_class": {"blur": {"iou": 0.5, "dice": 0.6, "pixel_precision": 0.7,
                                                   "pixel_recall": 0.8, "false_negative_rate": 0.2}}}}
        table = localizer_table(metrics)
        self.assertEqual(table[0]["damage"], "blur")
        text = markdown(damage, severity, table, 18)
        self.assertIn("accuracy 100.0%", text)
        self.assertIn("| blur | 0.500 | 0.600 | 70.0% | 80.0% |", text)


if __name__ == "__main__":
    unittest.main()
