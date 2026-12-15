import math
import unittest

import numpy as np

from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.quality.score import assess, combine, compare, eligible_from
from src.visualization.heatmap import block_scores, colorize, comparison_figure, overlay
from tests.test_quality import noisy, ridges


class HeatmapTests(unittest.TestCase):
    def setUp(self):
        self.clean = ridges(96)
        self.mask = np.ones(self.clean.shape, bool)

    def test_damaged_region_scores_lower(self):
        damaged = self.clean.copy()
        damaged[:, 48:] = noisy(self.clean, 80)[:, 48:]
        scores, _ = block_scores(damaged, self.mask, block=16)
        self.assertGreater(np.nanmean(scores[1:-1, 1:2]), np.nanmean(scores[1:-1, 4:5]))

    def test_excluded_blocks_are_nan(self):
        mask = self.mask.copy()
        mask[:32, :32] = False
        scores, coverage = block_scores(self.clean, mask, block=16)
        self.assertTrue(np.isnan(scores[:2, :2]).all())
        self.assertEqual(coverage[0, 0], 0.0)
        self.assertFalse(np.isnan(scores[3, 3]))

    def test_partial_edge_blocks(self):
        image = ridges(100)
        scores, _ = block_scores(image, np.ones(image.shape, bool), block=16)
        self.assertEqual(scores.shape, (7, 7))

    def test_colorize_and_overlay(self):
        scores = np.array([[0.0, 1.0], [np.nan, 0.5]])
        rgb = colorize(scores)
        self.assertGreater(rgb[0, 0, 0], rgb[0, 0, 1])  # poor -> red
        self.assertGreater(rgb[0, 1, 1], rgb[0, 1, 0])  # good -> green
        self.assertTrue((rgb[1, 0] == 128).all())       # unscored -> gray
        out = overlay(self.clean[:32, :32], scores, block=16)
        self.assertEqual(out.shape, (32, 32, 3))
        self.assertEqual(out.dtype, np.uint8)
        with self.assertRaises(ValueError):
            overlay(self.clean, scores, block=16)

    def test_unknown_metric(self):
        with self.assertRaises(ValueError):
            block_scores(self.clean, self.mask, metric="magic")

    def test_comparison_figure(self):
        fig = comparison_figure(noisy(self.clean, 40), self.clean, self.mask)
        self.assertEqual(len(fig.axes), 3)  # two panels + colorbar


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.clean = ridges(96)
        self.mask = np.ones(self.clean.shape, bool)

    def test_score_range_and_order(self):
        good = assess(self.clean, self.mask)
        bad = assess(noisy(self.clean, 60), self.mask)
        self.assertTrue(0 <= bad.score < good.score <= 100)
        self.assertEqual(good.coverage, 1.0)

    def test_combine_extremes(self):
        self.assertAlmostEqual(combine(0.0, 0.0, 100.0, 0.0), 0.0)
        self.assertGreater(combine(1e9, 1.0, 0.0, 1.0), 99.0)

    def test_no_eligible_pixels_skips_scoring(self):
        report = assess(self.clean, np.zeros(self.clean.shape, bool))
        self.assertFalse(report.scored)
        self.assertEqual(report.coverage, 0.0)
        self.assertIsNone(report.ridge_clarity)

    def test_compare_with_reference(self):
        damaged = noisy(self.clean, 30)
        result = compare(damaged, self.clean, self.mask, reference=self.clean)
        self.assertGreater(result.score_delta, 0)
        self.assertEqual(result.psnr_after, math.inf)
        self.assertLess(result.ssim_before, result.ssim_after)

    def test_compare_without_reference(self):
        result = compare(self.clean, self.clean, self.mask)
        self.assertIsNone(result.psnr_before)
        self.assertAlmostEqual(result.score_delta, 0.0)

    def test_eligible_from_restoration_result(self):
        request = RestorationRequest(
            self.clean, DamageType.NOISE, Severity.MILD, None, np.zeros(self.clean.shape, bool),
        )
        extra = np.zeros(self.clean.shape, bool)
        extra[:10] = True
        mask = eligible_from(RestorationResult(request, self.clean, extra))
        self.assertFalse(mask[:10].any())
        self.assertTrue(mask[10:].all())

        everything = RestorationResult(request, self.clean, np.ones(self.clean.shape, bool))
        self.assertFalse(eligible_from(everything).any())


if __name__ == "__main__":
    unittest.main()
