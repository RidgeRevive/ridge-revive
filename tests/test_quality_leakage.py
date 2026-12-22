"""Pixels outside the verified area, and their neighbourhoods, never reach a score."""
import unittest

import numpy as np

from src.quality.metrics import (contrast, noise_sigma, psnr, ridge_clarity, sharpness, ssim)
from src.quality.score import assess, compare
from src.visualization.heatmap import block_scores
from tests.test_quality import ridges


def scrambled(image, excluded, seed):
    out = image.copy()
    out[excluded] = np.random.default_rng(seed).integers(0, 256, int(excluded.sum()), dtype=np.uint8)
    return out


class LeakageTests(unittest.TestCase):
    def setUp(self):
        self.clean = ridges(96, period=7)
        self.excluded = np.zeros(self.clean.shape, bool)
        self.excluded[30:50, 40:60] = True   # interior hole
        self.excluded[:, 85:] = True         # strip at the border
        self.eligible = ~self.excluded

    def test_metrics_ignore_excluded_pixels_and_their_footprints(self):
        for seed in range(3):
            other = scrambled(self.clean, self.excluded, seed)
            for metric in (sharpness, contrast, noise_sigma, ridge_clarity):
                self.assertAlmostEqual(metric(other, self.eligible), metric(self.clean, self.eligible),
                                       places=9, msg=metric.__name__)
            self.assertEqual(psnr(self.clean, other, self.eligible), float("inf"))
            self.assertAlmostEqual(ssim(self.clean, other, self.eligible), 1.0, places=6)

    def test_score_and_comparison_ignore_excluded_pixels(self):
        other = scrambled(self.clean, self.excluded, 7)
        self.assertEqual(assess(other, self.eligible), assess(self.clean, self.eligible))
        result = compare(self.clean, other, self.eligible, reference=self.clean)
        self.assertAlmostEqual(result.score_delta, 0.0, places=9)
        self.assertEqual(result.before.coverage, result.after.coverage)

    def test_heatmap_blocks_ignore_excluded_pixels(self):
        other = scrambled(self.clean, self.excluded, 3)
        for metric in ("clarity", "sharpness"):
            a, cov_a = block_scores(self.clean, self.eligible, 16, metric)
            b, cov_b = block_scores(other, self.eligible, 16, metric)
            np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
            np.testing.assert_allclose(a[~np.isnan(a)], b[~np.isnan(b)], rtol=0, atol=1e-9)
            np.testing.assert_array_equal(cov_a, cov_b)

    def test_no_verified_pixels_gives_no_score(self):
        report = assess(self.clean, np.zeros(self.clean.shape, bool))
        self.assertFalse(report.scored)
        self.assertEqual(report.coverage, 0.0)
        self.assertIsNone(compare(self.clean, self.clean, np.zeros(self.clean.shape, bool)).score_delta)


if __name__ == "__main__":
    unittest.main()
