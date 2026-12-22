"""Fine-ridge blur regressions at the shared request boundary."""
import unittest

import cv2
import numpy as np

from src.common.contracts import DamageType, RestorationRequest, Severity
from src.restoration import AdaptiveRestorer
from src.restoration.fine_blur import use_fine_blur


class FineBlurTests(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.mgrid[:128, :128]
        self.damage = (self.x >= 25) & (self.x < 103)
        self.excluded = (self.x == 65) & (self.y == 75)

    def pair(self, period):
        phase = (0.8 * self.x + 0.6 * self.y) * (2 * np.pi / period)
        clean = np.rint(128 + 100 * np.cos(phase)).astype(np.uint8)
        blurred = cv2.GaussianBlur(clean, (5, 5), 0.8)
        return clean, np.where(self.damage, blurred, clean)

    def restore(self, image, severity):
        request = RestorationRequest(image, DamageType.BLUR, severity,
                                     self.damage, self.excluded)
        return AdaptiveRestorer().restore(request)

    def test_improvement_without_reordering_or_boundary_changes(self):
        for period in (2.7, 3.2, 3.8):
            clean, image = self.pair(period)
            for severity in (Severity.MILD, Severity.MODERATE):
                with self.subTest(period=period, severity=severity):
                    out = self.restore(image, severity).restored
                    self.assertLess(np.mean((out.astype(float) - clean)**2),
                                    np.mean((image.astype(float) - clean)**2))
                    fixed = (self.x < 27) | (self.x >= 101)
                    np.testing.assert_array_equal(out[fixed], image[fixed])
                    self.assertLessEqual(np.abs(out.astype(int) - image).max(), 16)
                    for offset in ((0, 1), (1, 0), (1, 1), (1, -1)):
                        def order(a):
                            return np.sign(a.astype(int) - np.roll(a, offset, (0, 1)))
                        np.testing.assert_array_equal(order(out), order(image))

    def test_flat_gaps_and_exclusion_invariance(self):
        _, image = self.pair(3.2)
        gap = (self.y == 42) | ((self.y >= 86) & (self.y < 90))
        image[gap] = 126
        first = self.restore(image, Severity.MODERATE)
        image[self.excluded] = 255
        second = self.restore(image, Severity.MODERATE)
        grown = (abs(self.x - 65) <= 2) & (abs(self.y - 75) <= 2)
        for result in (first, second):
            # Marks stay within the 5x5 footprint and never drop the original.
            self.assertFalse((result.exclusion_mask & ~grown).any())
            self.assertTrue(result.exclusion_mask[self.excluded].all())
            fixed = gap | grown | ~self.damage
            np.testing.assert_array_equal(result.restored[fixed], result.request.image[fixed])
            self.assertTrue((result.restored != result.request.image).any())
        np.testing.assert_array_equal(first.restored[~grown], second.restored[~grown])

    def test_no_evidence_or_severe(self):
        clean, image = self.pair(3.2)
        # Severe blur is not sharpened here: localized blur has separate tests
        # (tests/test_ridge_reconstruction.py).
        for source, severity in ((clean, Severity.MILD), (np.full_like(image, 128), Severity.MODERATE)):
            result = self.restore(source, severity)
            np.testing.assert_array_equal(result.restored, source)
            np.testing.assert_array_equal(result.exclusion_mask, self.excluded)
        for mask in (None, np.ones_like(self.damage), self.x == 60):
            request = RestorationRequest(image, DamageType.BLUR, Severity.MILD,
                                         mask, self.excluded)
            np.testing.assert_array_equal(AdaptiveRestorer().restore(request).restored, image)

    def test_coarse_ridges_keep_gabor_footprint(self):
        for period in (8, 9):
            _, image = self.pair(period)
            result = self.restore(image, Severity.MILD)
            self.assertFalse(use_fine_blur(result.request, ~self.excluded))
            grown = (abs(self.x - 65) <= 26) & (abs(self.y - 75) <= 26)
            np.testing.assert_array_equal(result.exclusion_mask, grown)

    def test_short_dotted_gap_without_exclusions(self):
        # Five of eight horizontal dots used to change. Protect the ends
        # as well as the interior without disabling nearby enhancement.
        self.excluded[:] = False
        clean, base = self.pair(3.8)
        for dy, dx in ((0, 2), (2, 0), (2, 2), (2, -2), (1, 2)):
            with self.subTest(direction=(dy, dx)):
                image = base.copy()
                dots = np.zeros_like(self.damage)
                dots[60 + dy * np.arange(8), 48 + dx * np.arange(8)] = True
                image[dots] = 123
                for level in (Severity.MILD, Severity.MODERATE):
                    result = self.restore(image, level)
                    out = result.restored
                    np.testing.assert_array_equal(out[dots], image[dots])
                    self.assertFalse(result.exclusion_mask.any())
                    nearby = self.damage & ~dots & (abs(self.y - 60) < 10)

                    def error(a):
                        return np.mean((a[nearby].astype(float) - clean[nearby])**2)

                    self.assertLess(error(out), error(image))
