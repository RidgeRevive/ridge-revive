"""Severe localized blur: ridges are regrown from the verified context."""
import unittest

import cv2
import numpy as np

from src.common.contracts import DamageType, RestorationRequest, Severity
from src.restoration import AdaptiveRestorer
from src.restoration.ridge_reconstruction import MARK_RADIUS


class RidgeReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.mgrid[:128, :128]
        phase = (0.8 * self.x + 0.6 * self.y) * (2 * np.pi / 7)
        self.clean = np.rint(128 + 100 * np.cos(phase)).astype(np.uint8)
        self.damage = (self.x >= 40) & (self.x < 88)
        # Heavy blur: almost no ridge oscillation survives inside the damage.
        heavy = cv2.GaussianBlur(self.clean, (0, 0), 4.0)
        self.image = np.where(self.damage, heavy, self.clean)
        self.none = np.zeros(self.clean.shape, bool)

    def restore(self, image=None, excluded=None, damage=None):
        request = RestorationRequest(self.image if image is None else image, DamageType.BLUR,
                                     Severity.SEVERE, self.damage if damage is None else damage,
                                     self.none if excluded is None else excluded)
        return AdaptiveRestorer().restore(request)

    @staticmethod
    def detail(image):
        work = image.astype(np.float64)
        return work - cv2.GaussianBlur(work, (0, 0), 4)

    def test_regrows_ridges_that_follow_the_context(self):
        result = self.restore()
        inside = self.damage & (self.y > 8) & (self.y < 120)
        before = np.corrcoef(self.detail(self.image)[inside], self.detail(self.clean)[inside])[0, 1]
        after = np.corrcoef(self.detail(result.restored)[inside], self.detail(self.clean)[inside])[0, 1]
        self.assertLess(abs(before), 0.3)
        self.assertGreater(after, 0.6)
        # Ridge contrast comes back inside; pixels outside the damage are untouched.
        self.assertGreater(result.restored[inside].std(), 3 * self.image[inside].std())
        np.testing.assert_array_equal(result.restored[~self.damage], self.image[~self.damage])
        self.assertTrue(result.matching_mask().all())

    def test_excluded_values_are_never_read_and_marks_stay_in_the_footprint(self):
        excluded = (abs(self.x - 64) <= 1) & (abs(self.y - 64) <= 1)
        first = self.restore(excluded=excluded)
        altered = self.image.copy()
        altered[excluded] = 255 - altered[excluded]
        second = self.restore(image=altered, excluded=excluded)
        np.testing.assert_array_equal(first.exclusion_mask, second.exclusion_mask)
        keep = ~excluded
        np.testing.assert_array_equal(first.restored[keep], second.restored[keep])
        np.testing.assert_array_equal(second.restored[excluded], altered[excluded])
        footprint = np.maximum(abs(self.x - 64), abs(self.y - 64)) <= MARK_RADIUS + 1
        self.assertFalse((first.exclusion_mask & ~(footprint & self.damage | excluded)).any())
        self.assertTrue(first.exclusion_mask[excluded].all())

    def test_without_verified_context_the_image_is_unchanged(self):
        everything = np.ones(self.clean.shape, bool)
        result = self.restore(damage=everything)
        np.testing.assert_array_equal(result.restored, self.image)


if __name__ == "__main__":
    unittest.main()
