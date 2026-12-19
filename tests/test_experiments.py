import csv
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.common.contracts import DamageType, RestorationRequest, Severity
from src.visualization.experiments import (DEFAULT_METHODS, compare_methods,
                                           evaluate_sample, load_manifest, main,
                                           method_a, method_b, read_csv,
                                           run_experiment, sign_test, summarize)
from tests.test_quality import noisy, ridges

FIELDS = ["path", "subject_id", "damage_type", "severity",
          "damage_mask_path", "exclusion_mask_path"]


def make_dataset(root: Path, subjects: int = 2) -> None:
    """Tiny dataset in the manifest layout: clean, noise and partial_missing."""
    (root / "images").mkdir()
    (root / "masks").mkdir()
    rows = []
    for sid in range(1, subjects + 1):
        stem = f"{sid:06d}-{sid}__finger"
        clean = ridges(64, period=8)
        mask = np.zeros(clean.shape, bool)
        mask[16:48, 16:48] = True
        cv2.imwrite(str(root / f"images/{stem}__clean__none.png"), clean)
        rows.append([f"images/{stem}__clean__none.png", sid, "clean", "none", "", ""])

        damaged = np.where(mask, noisy(clean, 25, seed=sid), clean).astype(np.uint8)
        cv2.imwrite(str(root / f"images/{stem}__noise__moderate.png"), damaged)
        cv2.imwrite(str(root / f"masks/{stem}__noise__moderate__damage.png"), mask * 255)
        rows.append([f"images/{stem}__noise__moderate.png", sid, "noise", "moderate",
                     f"masks/{stem}__noise__moderate__damage.png", ""])

        missing = np.where(mask, 180, clean).astype(np.uint8)
        cv2.imwrite(str(root / f"images/{stem}__partial_missing__mild.png"), missing)
        for kind in ("damage", "exclusion"):
            cv2.imwrite(str(root / f"masks/{stem}__partial_missing__mild__{kind}.png"), mask * 255)
        rows.append([f"images/{stem}__partial_missing__mild.png", sid, "partial_missing", "mild",
                     f"masks/{stem}__partial_missing__mild__damage.png",
                     f"masks/{stem}__partial_missing__mild__exclusion.png"])
    with open(root / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        w.writerows(rows)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_dataset(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_manifest_pairs_clean_reference(self):
        samples = load_manifest(self.root)
        self.assertEqual(len(samples), 4)  # clean rows skipped
        for s in samples:
            self.assertTrue(s.clean_path.name.endswith("__clean__none.png"))
            self.assertTrue(s.clean_path.exists())

    def test_missing_clean_reference_raises(self):
        (self.root / "manifest.csv").write_text(
            ",".join(FIELDS) + "\nimages/x__noise__mild.png,1,noise,mild,,\n")
        with self.assertRaises(FileNotFoundError):
            load_manifest(self.root)

    def test_method_a_is_identity(self):
        img = ridges(32)
        req = RestorationRequest(img, DamageType.NOISE, Severity.MILD, None,
                                 np.zeros(img.shape, bool))
        np.testing.assert_array_equal(method_a(req).restored, img)

    def test_method_b_writes_only_inside_damage(self):
        img = noisy(ridges(64), 20)
        mask = np.zeros(img.shape, bool)
        mask[10:30, 10:30] = True
        req = RestorationRequest(img, DamageType.NOISE, Severity.MILD, mask,
                                 np.zeros(img.shape, bool))
        out = method_b(req).restored
        np.testing.assert_array_equal(out[~mask], img[~mask])
        self.assertTrue((out[mask] != img[mask]).any())

    def test_rows_and_shared_region(self):
        sample = next(s for s in load_manifest(self.root) if s.damage_type == "noise")
        rows = evaluate_sample(sample)
        self.assertEqual([r["method"] for r in rows], ["A", "B", "C"])
        self.assertEqual(len({r["region_px"] for r in rows}), 1)
        a = rows[0]
        self.assertEqual(a["changed_frac"], 0.0)
        self.assertTrue(math.isfinite(a["psnr"]) and 0 < a["ssim"] <= 1)

    def test_excluded_damage_has_no_fidelity(self):
        sample = next(s for s in load_manifest(self.root) if s.damage_type == "partial_missing")
        for r in evaluate_sample(sample):
            self.assertEqual(r["region_px"], 0)
            self.assertTrue(math.isnan(r["psnr"]) and math.isnan(r["ssim"]))
            self.assertLess(r["coverage"], 1.0)

    def test_summary_and_paired_comparison(self):
        rows = run_experiment(load_manifest(self.root))
        summary = summarize(rows)
        noise_a = next(r for r in summary if r["damage_type"] == "noise" and r["method"] == "A")
        self.assertEqual(noise_a["n"], 2)
        self.assertEqual(noise_a["psnr_n"], 2)
        cmp = compare_methods(rows, "C", "A")
        noise = next(r for r in cmp if r["damage_type"] == "noise")
        self.assertEqual(noise["psnr_n"], 2)
        self.assertTrue(0.0 <= noise["psnr_win_rate"] <= 1.0)

    def test_sign_test(self):
        self.assertAlmostEqual(sign_test(5, 5), 1.0)
        self.assertAlmostEqual(sign_test(10, 0), 2 / 2 ** 10)
        self.assertTrue(math.isnan(sign_test(0, 0)))

    def test_cli_writes_tables_and_figures(self):
        out = self.root / "results"
        main(["--data", str(self.root), "--out", str(out)])
        for name in ("raw.csv", "summary.csv", "comparison.csv"):
            self.assertTrue((out / name).stat().st_size > 0)
        self.assertTrue((out / "figures" / "psnr_by_severity.png").exists())
        self.assertTrue((out / "figures" / "examples_moderate.png").exists())
        rows = read_csv(out / "raw.csv")
        self.assertEqual(len(rows), 4 * len(DEFAULT_METHODS))
        self.assertIsInstance(rows[0]["psnr"], float)


if __name__ == "__main__":
    unittest.main()
