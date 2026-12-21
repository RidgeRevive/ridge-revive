"""Topology and shared support checks for paired thinning."""
import unittest

import cv2
import numpy as np

from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.features.skeletonization import skeletonize_pair


class SkeletonTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((81, 81), 240, np.uint8)
        self.excluded = np.zeros_like(self.image, bool)
        self.extra = self.excluded.copy()

    def detect(self, restored=None, kind=DamageType.NOISE):
        request = RestorationRequest(self.image, kind, Severity.MILD, None, self.excluded)
        return skeletonize_pair(RestorationResult(
            request, self.image if restored is None else restored, self.extra
        ))

    def test_thick_lines_share_support_and_become_one_pixel_wide(self):
        self.image[38:43, 20:61] = 10
        restored = np.full_like(self.image, 240)
        restored[20:61, 40] = 10
        before, after = self.detect(restored)
        self.assertIs(before.eligible, after.eligible)
        expected = np.zeros_like(self.excluded)
        # Radius 3 for ridges and two full passes. Later changes are interior.
        expected[5:-5, 5:-5] = True
        np.testing.assert_array_equal(before.eligible, expected)
        self.assertTrue(before.skeleton[40, 24:57].all())
        self.assertFalse(before.skeleton[np.arange(81) != 40].any())
        np.testing.assert_array_equal(after.skeleton, restored == 10)
        for item in (before, after):
            self.assertIsNone(item.skip_reason)
            self.assertFalse(item.skeleton.flags.writeable)
            self.assertFalse(item.eligible.flags.writeable)

    def test_thick_vertical(self):
        self.image[20:61, 38:43] = 10
        output, _ = self.detect()
        self.assertTrue(output.skeleton[24:57, 40].all())
        self.assertEqual(output.skeleton.sum(axis=1).max(), 1)

    def test_diagonal_and_endpoints_are_preserved(self):
        cv2.line(self.image, (20, 20), (60, 60), 10)
        output, _ = self.detect()
        np.testing.assert_array_equal(output.skeleton, self.image == 10)

    def test_y_junction_stays_connected(self):
        for tip in ((20, 20), (60, 20), (40, 60)):
            cv2.line(self.image, (40, 40), tip, 10, 3)
        pixels = self.detect()[0].skeleton
        self.assertEqual(cv2.connectedComponents(pixels.astype(np.uint8))[0], 2)
        for y, x in ((20, 20), (20, 60), (60, 40)):
            self.assertTrue(pixels[y-4:y+5, x-4:x+5].any())
        self.assertFalse((pixels & (self.image != 10)).any())

    def test_ring_keeps_one_hole(self):
        cv2.circle(self.image, (40, 40), 16, 10, 3)
        pixels = self.detect()[0].skeleton
        self.assertLess(pixels.sum(), (self.image == 10).sum())
        self.assertEqual(cv2.connectedComponents(pixels.astype(np.uint8))[0], 2)
        self.assertEqual(cv2.connectedComponents((~pixels).astype(np.uint8), connectivity=4)[0], 3)

    def test_stable_line_still_requires_two_verified_passes(self):
        self.image[40, :] = 10
        self.excluded[35, 20] = self.extra[45, 55] = True
        invalid = self.excluded | self.extra
        self.image[invalid] = 0
        first = self.detect()
        self.image[invalid] = 255
        expected = np.zeros_like(invalid)
        expected[5:-5, 5:-5] = True
        expected[30:41, 15:26] = expected[40:51, 50:61] = False
        for left, right in zip(first, self.detect()):
            np.testing.assert_array_equal(left.eligible, expected)
            np.testing.assert_array_equal(left.skeleton, expected & (self.image == 10))
            np.testing.assert_array_equal(left.skeleton, right.skeleton)

    def test_insufficient_support_after_thinning(self):
        self.image[40, :] = 10
        self.extra[:] = True
        self.extra[36:45, :] = False
        for output in self.detect():
            self.assertFalse(output.eligible.any())
            self.assertFalse(output.skeleton.any())
            self.assertTrue(output.skip_reason)

    def test_unknown_scratch_and_uniform_image_skip(self):
        for kind in (DamageType.SCRATCH, DamageType.NOISE):
            for output in self.detect(kind=kind):
                self.assertTrue(output.skip_reason)
                self.assertFalse(output.skeleton.any())

    def test_one_uniform_side_keeps_skip_reason(self):
        self.image[40, 20:61] = 10
        before, after = self.detect(np.full_like(self.image, 240))
        self.assertIsNone(before.skip_reason)
        self.assertTrue(after.skip_reason)
        self.assertFalse(after.skeleton.any())

    def test_local_updates_near_exclusions_never_use_unverified_pixels(self):
        self.image[20:61, 20:61] = 10
        self.extra[36:45, 40] = True
        self.excluded[22, 23] = True
        invalid = self.extra | self.excluded
        self.image[invalid] = 0
        first = self.detect()
        self.image[invalid] = 255
        for left, right in zip(first, self.detect()):
            np.testing.assert_array_equal(left.eligible, right.eligible)
            np.testing.assert_array_equal(left.skeleton, right.skeleton)
            self.assertFalse(left.skeleton[~left.eligible].any())
            self.assertFalse(left.eligible[36:45, 35:46].any())
            self.assertTrue(left.eligible[5, 5])
