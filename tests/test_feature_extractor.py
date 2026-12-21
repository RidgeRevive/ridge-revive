"""Integration tests from restoration through descriptor generation."""
import unittest
from unittest.mock import patch

import numpy as np

from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.features import FingerprintFeatureExtractor
from src.features.descriptor import describe_pair
from src.restoration.adaptive_restorer import AdaptiveRestorer


class FeatureExtractorTests(unittest.TestCase):
    def setUp(self):
        self.extractor = FingerprintFeatureExtractor()
        self.image = np.full((101, 101), 180, np.uint8)
        self.image[50, 30:71] = 10
        self.mask = np.zeros_like(self.image, bool)

    def request(self, kind=DamageType.CLEAN):
        severity = Severity.NONE if kind == DamageType.CLEAN else Severity.MILD
        return RestorationRequest(self.image, kind, severity, None, self.mask)

    def test_restorer_handoff_and_single_pass(self):
        result = AdaptiveRestorer().restore(self.request())
        with patch.object(RestorationResult, "matching_mask", autospec=True,
                          side_effect=RestorationResult.matching_mask) as check:
            pair = self.extractor.extract(result)
            check.assert_called_once_with(result)
        self.assertIsNone(pair.skip_reason)
        self.assertEqual(pair.verified_fraction, 1)
        self.assertEqual(pair.before, pair.after)
        self.assertEqual(pair.before.descriptor_count, 2)
        self.assertEqual(pair.before.detected, pair.before.extraction.features.minutiae)
        self.assertEqual((pair.before.extraction, pair.after.extraction), describe_pair(result))

    def test_display_points_can_outnumber_descriptors(self):
        self.mask[0, 0] = True
        extra = np.zeros_like(self.mask)
        extra[50, 15] = True
        result = RestorationResult(self.request(), self.image, extra)
        pair = self.extractor.extract(result)
        self.assertAlmostEqual(pair.verified_fraction, 1 - 2 / self.image.size)
        for side in (pair.before, pair.after):
            self.assertEqual(len(side.detected), 2)
            self.assertEqual(side.descriptor_count, 1)
            self.assertEqual(side.extraction.features.minutiae[0].x, 70)

    def test_unknown_scratch_blocks_pair(self):
        result = AdaptiveRestorer().restore(self.request(DamageType.SCRATCH))
        pair = self.extractor.extract(result)
        self.assertEqual(pair.verified_fraction, 0)
        self.assertTrue(pair.skip_reason)
        self.assertTrue(pair.before.extraction.skipped)
        self.assertTrue(pair.after.extraction.skipped)

    def test_after_only_failure_preserves_before(self):
        result = RestorationResult(self.request(DamageType.NOISE), np.zeros_like(self.image), self.mask)
        pair = self.extractor.extract(result)
        self.assertEqual(pair.before.descriptor_count, 2)
        self.assertTrue(pair.after.extraction.skipped)
        self.assertIn("After", pair.skip_reason)

    def test_empty_extraction_blocks_comparison(self):
        self.image[50, 12:89] = 10
        pair = self.extractor.extract(AdaptiveRestorer().restore(self.request()))
        self.assertFalse(pair.before.extraction.skipped)
        self.assertEqual(pair.before.descriptor_count, 0)
        self.assertTrue(pair.skip_reason)

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            self.extractor.extract(self.image)

    def test_remote_thick_patch_preserves_all_endpoints(self):
        image = np.full((161, 161), 210, np.uint8)
        image[40:121:10, 35:126] = 20
        mask = np.zeros_like(image, bool)
        request = RestorationRequest(image, DamageType.LOW_CONTRAST, Severity.MILD, None, mask)
        baseline = self.extractor.extract(RestorationResult(request, image, mask))
        self.assertEqual(baseline.before.descriptor_count, 18)
        for size in (15, 30, 50):
            with self.subTest(size=size):
                restored = image.copy()
                restored[56:56+size, 56:56+size] = 20
                pair = self.extractor.extract(RestorationResult(request, restored, mask))
                self.assertEqual(pair.before, baseline.before)
                self.assertEqual(pair.after.descriptor_count, 18)
                self.assertIsNone(pair.skip_reason)
