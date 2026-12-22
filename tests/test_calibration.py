import tempfile
import unittest
from pathlib import Path

from src.quality import calibration
from tests.test_experiments import make_dataset


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_dataset(self.root, subjects=2)

    def tearDown(self):
        self.tmp.cleanup()

    def test_fit_and_evaluate_on_held_out_subject(self):
        rows = calibration.collect(str(self.root), calib_subjects={"1"})
        self.assertTrue(any(r["damage_type"] == "augmented" for r in rows))
        self.assertFalse(any(r["split"] == "test" and r["damage_type"] == "augmented"
                             for r in rows))
        reference, weights = calibration.fit(rows)
        self.assertEqual(set(reference), set(calibration.METRICS))
        self.assertTrue(all(w >= 0 for w in weights.values()))
        report = calibration.evaluate(rows, reference, weights)
        self.assertGreater(report["n"], 0)
        self.assertIn(("clean", "none"), report["means"])


if __name__ == "__main__":
    unittest.main()
