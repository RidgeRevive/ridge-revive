"""End-to-end descriptor geometry, normalization and exclusion checks."""
import unittest

import numpy as np

from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.features.descriptor import describe_pair, describe_with_detections
from src.features.types import MinutiaType


class DescriptorTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((101, 101), 100, np.uint8)
        self.image[50, 30:71] = 10
        self.excluded = np.zeros_like(self.image, bool)
        self.extra = self.excluded.copy()

    def describe(self, restored=None, kind=DamageType.NOISE):
        request = RestorationRequest(self.image, kind, Severity.MILD, None, self.excluded)
        return describe_pair(RestorationResult(
            request, self.image if restored is None else restored, self.extra
        ))

    def test_rows_are_aligned_and_normalized(self):
        before, after = self.describe(self.image * 2 + 10)
        for output in (before, after):
            self.assertFalse(output.skipped)
            points = output.features.minutiae
            self.assertEqual([(p.x, p.y) for p in points], [(30, 50), (70, 50)])
            self.assertTrue(all(p.kind == MinutiaType.ENDING for p in points))
            rows = np.asarray(output.features.descriptors)
            self.assertEqual(rows.shape, (2, 25))
            np.testing.assert_allclose(rows.mean(axis=1), 0, atol=1e-12)
            np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1)
        np.testing.assert_allclose(before.features.descriptors, after.features.descriptors)

    def test_rotation_and_translation(self):
        # Asymmetric context distinguishes the two ends without creating a ridge.
        self.image[54, 30] = 135
        moved = np.roll(np.rot90(self.image, -1), 5, axis=1)
        before, after = self.describe(moved)
        self.assertEqual(len(before.features.minutiae), 2)
        self.assertFalse(np.allclose(*before.features.descriptors))
        np.testing.assert_allclose(before.features.descriptors, after.features.descriptors)

    def test_full_support_including_interpolation_and_prior_filters(self):
        # 3 ridge + 2 stable thinning + 2 trace + 7 descriptor = 14.
        for distance, expected in ((14, [70]), (15, [30, 70])):
            self.extra.fill(False)
            self.extra[50-distance, 30-distance] = True
            for output in self.describe():
                self.assertEqual([p.x for p in output.features.minutiae], expected)
                self.assertEqual(len(output.features.descriptors), len(expected))

    def test_excluded_values_cannot_change_rows(self):
        self.excluded[50, 5] = self.extra[50, 95] = True
        first = self.describe()
        self.image[self.excluded | self.extra] = 0
        for left, right in zip(first, self.describe()):
            self.assertEqual(len(left.features.minutiae), 2)
            self.assertEqual(left.features, right.features)

    def test_empty_features_when_endings_are_too_close_to_border(self):
        self.image[50, 12:89] = 10
        for output in self.describe():
            self.assertFalse(output.skipped)
            self.assertEqual(output.features.descriptors, ())
            self.assertEqual(output.features.minutiae, ())

    def test_unavailable_support_skips_both(self):
        self.extra[:37] = self.extra[64:] = True
        for output in self.describe():
            self.assertIn("descriptor", output.skip_reason)
            self.assertIsNone(output.features)

    def test_unlocalized_damage_and_constant_restoration(self):
        for item in self.describe(kind=DamageType.SCRATCH):
            self.assertTrue(item.skipped)
        before, after = self.describe(np.full_like(self.image, 100))
        self.assertFalse(before.skipped)
        self.assertTrue(after.skipped)

    def test_variable_ring_support_includes_interpolation_margin(self):
        request = RestorationRequest(self.image, DamageType.NOISE, Severity.MILD, None, self.excluded)
        for outer in (3, 6, 9, 12):
            radii = (outer // 3, 2 * outer // 3, outer)
            for offset, count in ((8 + outer, 1), (9 + outer, 2)):
                mask = self.extra.copy()
                mask[50-offset, 30-offset] = True
                result = RestorationResult(request, self.image, mask)
                for _, output in describe_with_detections(result, radii=radii):
                    self.assertEqual(len(output.features.descriptors), count)
                    self.assertEqual(len(output.features.descriptors[0]), 25)

    def test_reject_invalid_rings(self):
        request = RestorationRequest(self.image, DamageType.NOISE, Severity.MILD, None, self.excluded)
        result = RestorationResult(request, self.image, self.extra)
        for radii in ((1, 2), (0, 2, 3), (1, 3, 2), (1, 2, 2), (True, 2, 3)):
            with self.assertRaises(ValueError):
                describe_with_detections(result, radii=radii)
