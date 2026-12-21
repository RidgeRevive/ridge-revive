"""Synthetic ridge geometry and mask propagation tests."""
import unittest

import numpy as np

from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.features.ridges import detect_ridges_pair


class RidgeTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((25, 25), 230, np.uint8)
        self.excluded = np.zeros_like(self.image, bool)
        self.extra = self.excluded.copy()

    def detect(self, restored=None, kind=DamageType.NOISE):
        request = RestorationRequest(self.image, kind, Severity.MILD, None, self.excluded)
        result = RestorationResult(request, self.image if restored is None else restored, self.extra)
        return detect_ridges_pair(result)

    def test_before_after_tangents(self):
        self.image[11:14, :] = 20
        before, after = self.detect(self.image.T)
        self.assertIs(before.eligible, after.eligible)
        for output, angle in ((before, 0), (after, np.pi / 2)):
            self.assertIsNone(output.skip_reason)
            self.assertAlmostEqual(output.orientation[12, 12], angle)
            self.assertAlmostEqual(output.coherence[12, 12], 1)
            self.assertTrue(np.isnan(output.orientation[~output.ridges]).all())
            self.assertFalse(output.coherence[~output.ridges].any())
            for field in (output.eligible, output.ridges, output.orientation, output.coherence):
                self.assertFalse(field.flags.writeable)

    def test_diagonal_tangents(self):
        np.fill_diagonal(self.image, 20)
        before, after = self.detect(self.image[:, ::-1])
        self.assertAlmostEqual(before.orientation[12, 12], np.pi / 4)
        self.assertAlmostEqual(after.orientation[12, 12], 3 * np.pi / 4)

    def test_noise_removal_preserves_tips_and_gap(self):
        self.image[5, 5] = 10
        self.image[8, 8] = self.image[9, 9] = 10
        self.image[15, 5:8] = self.image[15, 9:14] = 10
        output, _ = self.detect()
        expected = self.image == 10
        expected[:10] = False
        np.testing.assert_array_equal(output.ridges, expected)

    def test_ambiguous_junction_is_retained(self):
        self.image[12, :] = self.image[:, 12] = 10
        output, _ = self.detect()
        self.assertTrue(output.ridges[12, 12])
        self.assertTrue(np.isnan(output.orientation[12, 12]))
        self.assertEqual(output.coherence[12, 12], 0)

    def test_complete_support_including_corners_and_borders(self):
        self.image[12, :] = 10
        self.excluded[9, 8] = self.extra[15, 17] = True
        before, after = self.detect()
        expected = np.zeros_like(self.excluded)
        expected[3:-3, 3:-3] = True
        expected[6:13, 5:12] = expected[12:19, 14:21] = False
        for output in (before, after):
            np.testing.assert_array_equal(output.eligible, expected)
            np.testing.assert_array_equal(output.ridges, expected & (self.image == 10))

    def test_excluded_intensities_cannot_change_output(self):
        self.image[12, :] = 10
        self.excluded[12, 6] = self.extra[11, 17] = True
        self.image[self.excluded | self.extra] = 0
        first = self.detect()
        self.image[self.excluded | self.extra] = 255
        for left, right in zip(first, self.detect()):
            self.assertTrue(left.ridges.any())
            np.testing.assert_array_equal(left.ridges, right.ridges)
            np.testing.assert_array_equal(left.orientation, right.orientation)
            np.testing.assert_array_equal(left.coherence, right.coherence)

    def test_no_contrast_or_only_noise(self):
        noisy = self.image.copy()
        noisy[12, 12] = 10
        before, after = self.detect(noisy)
        for output in (before, after):
            self.assertTrue(output.skip_reason)
            self.assertFalse(output.ridges.any())

    def test_no_complete_neighborhood(self):
        self.image[12, :] = 10
        self.extra[::5, :] = True
        for output in self.detect():
            self.assertTrue(output.skip_reason)
            self.assertFalse(output.eligible.any())

    def test_unknown_scratch_skips_both(self):
        self.image[12, :] = 10
        for output in self.detect(kind=DamageType.SCRATCH):
            self.assertTrue(output.skip_reason)
            self.assertFalse(output.eligible.any())
            self.assertFalse(output.ridges.any())
