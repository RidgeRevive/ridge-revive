"""Mask and intensity invariants for fingerprint binarization."""
import unittest
from unittest.mock import patch

import numpy as np

from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.features.binarization import binarize_pair


class BinarizationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.array([[90, 94, 90], [94, 90, 94]], dtype=np.uint8)
        self.excluded = np.zeros_like(self.image, dtype=bool)
        self.extra = self.excluded.copy()

    def result(self, restored=None, kind=DamageType.LOW_CONTRAST):
        request = RestorationRequest(self.image, kind, Severity.MILD, None, self.excluded)
        return RestorationResult(request, self.image if restored is None else restored, self.extra)

    def test_low_contrast_and_restored_thresholds(self):
        restored = np.where(self.image == 90, 0, 255).astype(np.uint8)
        result = self.result(restored)
        before, after = binarize_pair(result)
        self.assertEqual((before.threshold, after.threshold), (90, 0))
        for output in (before, after):
            self.assertIsNone(output.skip_reason)
            self.assertEqual(output.ridges.dtype, np.bool_)
            np.testing.assert_array_equal(output.ridges, self.image == 90)
            self.assertFalse(output.ridges.flags.writeable)
            self.assertFalse(output.eligible.flags.writeable)
        np.testing.assert_array_equal(result.request.image, self.image)
        np.testing.assert_array_equal(result.restored, restored)

    def test_exclusions_do_not_affect_histogram_or_labels(self):
        self.excluded[0, 0] = True
        self.extra[1, 2] = True
        invalid = self.excluded | self.extra
        for value in (0, 255):
            self.image[invalid] = value
            before, after = binarize_pair(self.result())
            self.assertIs(before.eligible, after.eligible)
            for output in (before, after):
                np.testing.assert_array_equal(output.eligible, ~invalid)
                self.assertEqual(output.threshold, 90)
                np.testing.assert_array_equal(output.ridges, (self.image == 90) & ~invalid)

    def test_unlocalized_scratch_skips_thresholding(self):
        with patch("src.features.binarization.cv2.threshold") as threshold:
            for output in binarize_pair(self.result(kind=DamageType.SCRATCH)):
                self.assertFalse(output.eligible.any())
                self.assertTrue(output.skip_reason)
                self.assertIsNone(output.ridges)
                self.assertIsNone(output.threshold)
            threshold.assert_not_called()

    def test_uniform_inputs_have_no_ridge_map(self):
        for value in (0, 127, 255):
            self.image.fill(value)
            for output in binarize_pair(self.result()):
                self.assertTrue(output.eligible.all())
                self.assertTrue(output.skip_reason)
                self.assertIsNone(output.ridges)
                self.assertIsNone(output.threshold)

    def test_contrast_outside_mask_is_ignored(self):
        self.excluded[:] = self.image == 94
        before, after = binarize_pair(self.result())
        for output in (before, after):
            self.assertIsNone(output.ridges)
            self.assertTrue(output.skip_reason)

    def test_only_restored_image_is_uniform(self):
        before, after = binarize_pair(self.result(np.zeros_like(self.image)))
        self.assertIsNone(before.skip_reason)
        self.assertTrue(after.skip_reason)
        self.assertIsNone(after.ridges)
