"""Paired comparisons through the mask-aware extraction pipeline."""
import unittest

import numpy as np

from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.matching import MLMatcher, compare_matching


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.full = np.full((141, 141), 200, np.uint8)
        self.full[40:101:20, 35:106] = 10
        self.partial = self.full.copy()
        self.partial[40] = 200
        self.flat = np.full_like(self.full, 200)
        self.mask = np.zeros_like(self.full, bool)
        self.ref = self.result(self.full)

    def result(self, original, restored=None, extra=None, kind=DamageType.NOISE):
        request = RestorationRequest(original, kind, Severity.MILD, None, self.mask)
        return RestorationResult(request, original if restored is None else restored,
                                 self.mask if extra is None else extra)

    def test_improvement_with_fixed_original_reference(self):
        reference = self.result(self.full, self.partial)
        report = compare_matching(self.result(self.partial, self.full), reference)
        self.assertIsNone(report.skip_reason)
        self.assertEqual(report.reference.descriptor_count, 8)
        self.assertEqual(report.before.matched_count, 6)
        self.assertEqual(report.after.matched_count, 8)
        self.assertEqual(report.detected_delta, 2)
        self.assertEqual(report.matched_delta, 2)
        self.assertAlmostEqual(report.similarity_delta, 100 - 1200 / 14)

    def test_degradation_and_no_change(self):
        report = compare_matching(self.result(self.full, self.partial), self.ref)
        self.assertLess(report.similarity_delta, 0)
        self.assertEqual(report.matched_delta, -2)
        same = compare_matching(self.result(self.full), self.ref)
        self.assertEqual(same.similarity_delta, 0)
        self.assertEqual(same.matched_delta, 0)

    def test_partial_failure_keeps_before(self):
        report = compare_matching(self.result(self.full, self.flat), self.ref)
        self.assertEqual(report.before.match.similarity, 100)
        self.assertIsNone(report.after.matched_count)
        self.assertIsNone(report.similarity_delta)
        self.assertIsNone(report.matched_delta)
        self.assertIsNone(report.detected_delta)
        self.assertIn("After", report.skip_reason)

    def test_reference_exclusions(self):
        blocked = self.result(self.full, extra=~self.mask)
        report = compare_matching(self.result(self.full), blocked)
        self.assertEqual(report.reference_verified_fraction, 0)
        self.assertEqual(report.verified_fraction, 1)
        self.assertTrue(report.before.match.skipped)
        self.assertTrue(report.after.match.skipped)
        self.assertIsNone(report.similarity_delta)

    def test_unlocalized_probe(self):
        report = compare_matching(self.result(self.full, kind=DamageType.SCRATCH), self.ref)
        self.assertEqual(report.verified_fraction, 0)
        self.assertTrue(report.skip_reason)
        self.assertIsNone(report.matched_delta)

    def test_excluded_changes_cannot_improve_score(self):
        extra = self.mask.copy()
        extra[40] = True
        report = compare_matching(self.result(self.partial, self.full, extra), self.ref)
        self.assertAlmostEqual(report.verified_fraction, 140 / 141)
        self.assertEqual(report.similarity_delta, 0)
        self.assertEqual(report.matched_delta, 0)

    def test_same_ml_coefficients_for_both_scores(self):
        model = MLMatcher((1., 0., 0., 0., 0., 0.), -1.)
        report = compare_matching(self.result(self.partial, self.full), self.ref, model)
        self.assertAlmostEqual(report.after.match.similarity, 50)
        self.assertGreater(report.similarity_delta, 0)

    def test_reject_self_reference(self):
        with self.assertRaises(ValueError):
            compare_matching(self.ref, self.ref)
