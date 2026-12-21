"""Classical matching geometry, scoring and extraction integration."""
from math import pi
import unittest

import numpy as np

from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.features import FingerprintFeatureExtractor
from src.features.types import ExtractionResult, FeatureSet, Minutia, MinutiaType
from src.matching import ClassicalMatcher


POINTS = ((10, 10), (40, 15), (20, 60), (60, 70))


def sample(points=POINTS, angle=0, kind=MinutiaType.ENDING, rows=None):
    items = tuple(Minutia(x, y, kind, angle, 1) for x, y in points)
    if rows is None:
        rows = tuple(tuple(row) for row in np.eye(4)[:len(points)])
    return ExtractionResult(FeatureSet(items, rows))


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.match = ClassicalMatcher().match
        self.probe = sample()

    def test_identity(self):
        result = self.match(self.probe, self.probe)
        self.assertEqual(result.similarity, 100)
        self.assertEqual(result.pairs, tuple((i, i) for i in range(4)))

    def test_rotation_translation_and_wraparound(self):
        rotated = sample([(100-y, x+7) for x, y in POINTS], pi/4)
        result = self.match(sample(angle=7*pi/4), rotated)
        self.assertEqual(result.similarity, 100)
        self.assertAlmostEqual(result.alignment.angle, pi/2)
        self.assertAlmostEqual(result.alignment.dx, 100)
        self.assertAlmostEqual(result.alignment.dy, 7)

    def test_position_outlier(self):
        other = sample(POINTS[:3] + ((240, 150),))
        result = self.match(self.probe, other)
        self.assertEqual(result.similarity, 75)
        self.assertEqual(result.pairs, ((0, 0), (1, 1), (2, 2)))

    def test_incompatible_types_or_descriptors(self):
        for other in (sample(kind=MinutiaType.BIFURCATION),
                      sample(rows=tuple(tuple(row) for row in -np.eye(4)))):
            result = self.match(self.probe, other)
            self.assertFalse(result.skipped)
            self.assertEqual(result.similarity, 0)
            self.assertIsNone(result.alignment)

    def test_ties_and_partial_overlap(self):
        row = (1., 0.)
        left = sample(rows=(row,) * 4)
        right = sample(POINTS[:3][::-1], rows=(row,) * 3)
        result = self.match(left, right)
        self.assertEqual(result.pairs, ((0, 2), (1, 1), (2, 0)))
        self.assertAlmostEqual(result.similarity, 600/7)

    def test_one_reference_cannot_be_reused(self):
        left = sample(((10, 10), (11, 10), (12, 10)), rows=((1., 0.),) * 3)
        right = sample(POINTS[:3], rows=((1., 0.), (0., 1.), (0., -1.)))
        self.assertEqual(self.match(left, right).similarity, 0)

    def test_insufficient_or_skipped(self):
        for item in (sample(()), sample(POINTS[:2]), ExtractionResult(None, "Excluded")):
            for result in (self.match(item, self.probe), self.match(self.probe, item)):
                self.assertTrue(result.skipped)
                self.assertIsNone(result.similarity)

    def test_invalid_inputs(self):
        with self.assertRaises(TypeError):
            self.match(self.probe.features, self.probe)
        with self.assertRaises(ValueError):
            self.match(self.probe, sample(rows=((1.,),) * 4))

    def test_extraction_handoff_and_unknown_scratch(self):
        image = np.full((141, 141), 200, np.uint8)
        image[40:101:20, 35:106] = 10
        mask = np.zeros_like(image, bool)

        def extract(kind, pixels):
            request = RestorationRequest(pixels, kind, Severity.MILD, None, mask)
            result = RestorationResult(request, pixels, mask)
            return FingerprintFeatureExtractor().extract(result).before.extraction

        left = extract(DamageType.NOISE, image)
        right = extract(DamageType.NOISE, np.rot90(image))
        self.assertEqual(self.match(left, right).similarity, 100)
        blocked = extract(DamageType.SCRATCH, image)
        self.assertTrue(self.match(blocked, right).skipped)

    def test_consensus_threshold_does_not_hide_trials(self):
        left = sample(POINTS[:3])
        result = ClassicalMatcher(min_matches=4).match(left, left)
        self.assertFalse(result.skipped)
        self.assertEqual(result.similarity, 0)
        self.assertEqual(result.pairs, ())

    def test_position_tolerance(self):
        right = sample(POINTS[:3] + ((67, 70),))
        self.assertEqual(self.match(self.probe, right).similarity, 75)
        self.assertEqual(ClassicalMatcher(position_px=8).match(self.probe, right).similarity, 100)

    def test_angle_tolerance(self):
        original = self.probe.features
        last = Minutia(60, 70, MinutiaType.ENDING, pi / 5, 1)
        right = ExtractionResult(FeatureSet(original.minutiae[:3] + (last,), original.descriptors))
        self.assertEqual(self.match(self.probe, right).similarity, 75)
        self.assertEqual(ClassicalMatcher(angle_deg=45).match(self.probe, right).similarity, 100)

    def test_descriptor_tolerance(self):
        rows = np.eye(4)
        rows[-1] = [0.6, 0.36, 0, np.sqrt(1 - 0.6**2 - 0.36**2)]
        right = sample(rows=tuple(map(tuple, rows)))
        self.assertEqual(self.match(self.probe, right).similarity, 75)
        self.assertEqual(ClassicalMatcher(max_distance=0.85).match(self.probe, right).similarity, 100)

    def test_invalid_matcher_settings(self):
        for kwargs in (dict(angle_deg=181), dict(position_px=0), dict(max_distance=np.nan),
                       dict(min_matches=2), dict(min_matches=3.5), dict(angle_deg=True)):
            with self.assertRaises(ValueError):
                ClassicalMatcher(**kwargs)
