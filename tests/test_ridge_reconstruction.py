"""Localized Gaussian blur should not generate periodic stripes."""
import unittest

import cv2
import numpy as np

from src.common.contracts import DamageType, RestorationRequest, Severity
from src.features.masking import prepare_masks
from src.restoration import AdaptiveRestorer
from src.integration.classification import describe_restoration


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

    def test_local_deblur_reduces_error_without_touching_context(self):
        for severity, sigma in ((Severity.MODERATE, 1.5), (Severity.SEVERE, 2.5)):
            damaged = np.where(self.damage, cv2.GaussianBlur(self.clean, (0, 0), sigma), self.clean)
            req = RestorationRequest(damaged, DamageType.BLUR, severity, self.damage, self.none)
            self.assertEqual(describe_restoration(req).method, "deblur")
            result = AdaptiveRestorer().restore(req)
            masks = prepare_masks(result, detector_radius=1, descriptor_radius=2)
            self.assertFalse(masks.eligible[self.damage].any())
            self.assertFalse(masks.centers[:, 38:90].any())
            self.assertTrue(masks.centers[:, 10:30].any())
            out = result.restored
            self.assertLess(cv2.norm(out, self.clean), cv2.norm(damaged, self.clean))
            np.testing.assert_array_equal(out[~self.damage], damaged[~self.damage])

    def test_flat_gap_is_not_filled_with_synthetic_ridges(self):
        flat = np.where(self.damage, 128, self.clean).astype(np.uint8)
        np.testing.assert_array_equal(self.restore(image=flat).restored, flat)

    def test_overpainted_constant_cutout_is_excluded(self):
        flat = np.where(self.damage, 58, self.clean).astype(np.uint8)
        wide = (self.x >= 36) & (self.x < 92)
        for level in (Severity.MODERATE, Severity.SEVERE):
            req = RestorationRequest(flat, DamageType.BLUR, level, wide, self.none)
            self.assertEqual(describe_restoration(req).method, "flat_gap")
            result = AdaptiveRestorer().restore(req)
            np.testing.assert_array_equal(result.restored, flat)
            np.testing.assert_array_equal(result.matching_mask(), ~wide)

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
        np.testing.assert_array_equal(first.exclusion_mask, excluded)
        np.testing.assert_array_equal(first.restored, self.image)

    def test_without_verified_context_the_image_is_unchanged(self):
        everything = np.ones(self.clean.shape, bool)
        result = self.restore(damage=everything)
        np.testing.assert_array_equal(result.restored, self.image)


if __name__ == "__main__":
    unittest.main()
