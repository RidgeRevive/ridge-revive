"""End-to-end minutia detection on synthetic verified fingerprints."""
import unittest
from math import pi

import cv2
import numpy as np

from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.features.minutiae import extract_minutiae_pair
from src.features.types import MinutiaType


class MinutiaeTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((81, 81), 220, np.uint8)
        self.excluded = np.zeros_like(self.image, bool)
        self.extra = self.excluded.copy()

    def detect(self, restored=None, kind=DamageType.NOISE):
        request = RestorationRequest(self.image, kind, Severity.MILD, None, self.excluded)
        return extract_minutiae_pair(RestorationResult(
            request, self.image if restored is None else restored, self.extra
        ))

    def test_coordinates_and_inward_directions(self):
        self.image[31, 15:60] = 10
        before, after = self.detect(self.image.T)
        self.assertIs(before.centers, after.centers)
        self.assertFalse(before.centers.flags.writeable)
        self.assertEqual([(p.x, p.y, p.orientation) for p in before.minutiae],
                         [(15, 31, 0), (59, 31, pi)])
        self.assertEqual([p.orientation for p in after.minutiae], [pi/2, 3*pi/2])
        for p in before.minutiae + after.minutiae:
            self.assertEqual(p.kind, MinutiaType.ENDING)
            self.assertEqual(p.quality, 1)

    def test_y_fork(self):
        for tip in ((20, 20), (60, 20), (40, 60)):
            cv2.line(self.image, (40, 40), tip, 10)
        points = self.detect()[0].minutiae
        self.assertEqual(len(points), 4)
        fork, = [p for p in points if p.kind == MinutiaType.BIFURCATION]
        self.assertEqual((fork.x, fork.y, fork.orientation), (40, 40, pi/2))

    def test_t_fork(self):
        self.image[40, 20:61] = self.image[40:61, 40] = 10
        points = self.detect()[0].minutiae
        self.assertEqual(len(points), 4)
        self.assertEqual(sum(p.kind == MinutiaType.BIFURCATION for p in points), 1)

    def test_crossing_is_not_a_fork(self):
        self.image[40, 20:61] = self.image[20:61, 40] = 10
        points = self.detect()[0].minutiae
        self.assertEqual(len(points), 4)
        self.assertTrue(all(p.kind == MinutiaType.ENDING for p in points))

    def test_short_spur(self):
        self.image[40, 20:61] = self.image[40:43, 40] = 10
        self.assertEqual([p.x for p in self.detect()[0].minutiae], [20, 60])

    def test_border_and_exclusions_cannot_create_endings(self):
        self.image[40, :] = 10
        self.excluded[40, 20] = self.extra[40, 60] = True
        for value in (0, 255):
            self.image[self.excluded | self.extra] = value
            for output in self.detect():
                self.assertIsNone(output.skip_reason)
                self.assertEqual(output.minutiae, ())
                self.assertFalse(output.centers[40, 28])
                self.assertTrue(output.centers[40, 29])

    def test_unverified_corner_rejects_one_tip(self):
        self.image[40, 20:61] = 10
        self.extra[32, 12] = True
        for output in self.detect():
            self.assertEqual([p.x for p in output.minutiae], [60])

    def test_skips_and_empty_detection_are_distinct(self):
        self.image[40, 20:23] = 10
        before, after = self.detect(np.full_like(self.image, 200))
        self.assertIsNone(before.skip_reason)
        self.assertEqual(before.minutiae, ())
        self.assertTrue(after.skip_reason)
        for item in self.detect(kind=DamageType.PARTIAL_MISSING):
            self.assertTrue(item.skip_reason)
            self.assertEqual(item.minutiae, ())
