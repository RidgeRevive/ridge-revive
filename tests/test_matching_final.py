"""Regression tests for decisions and unavailable final comparisons."""
import unittest

from src.features.types import ExtractionResult
from src.matching import ClassicalMatcher, MLMatcher, MatchResult
from src.matching.final_evaluation import summarize


class FinalMatchingTests(unittest.TestCase):
    def test_inclusive_threshold_and_skips(self):
        model = MLMatcher((0.,) * 6, 0., 60.)
        self.assertIs(model.accepts(MatchResult(60.)), True)
        self.assertIs(model.accepts(MatchResult(59.9)), False)
        self.assertIsNone(model.accepts(MatchResult(None, skip_reason="Blocked")))
        with self.assertRaises(ValueError):
            MLMatcher(model.weights, 0.).accepts(MatchResult(90.))

    def test_no_eligible_pairs(self):
        blocked = ExtractionResult(None, "No verified region")
        pairs = [(same, blocked, blocked, blocked) for same in (True, False)]
        rows = list(summarize("classical", ClassicalMatcher(), 5., pairs))
        self.assertEqual([r["stage"] for r in rows], ["before", "after"])
        for row in rows:
            self.assertEqual(row["excluded_pairs"], 2)
            self.assertEqual(row["skipped"], 2)
            for metric in ("accuracy", "far", "frr", "eer", "auc"):
                self.assertIsNone(row[metric])

    def test_radius_summary_preserves_unavailable_samples(self):
        from src.common.contracts import DamageType
        from src.matching.experiments.radius_study import summarize as radius_summary

        blocked = ExtractionResult(None, "Blocked")
        samples = [(key, DamageType.CLEAN, blocked, blocked) for key in (1, 2)]
        samples.append((1, DamageType.SCRATCH, blocked, blocked))
        rows = radius_summary(samples, (2, 4, 6), "validation")
        self.assertEqual(rows[0]["attempts"], 1)
        self.assertEqual(rows[0]["genuine"], 0)
        self.assertIsNone(rows[0]["after_frr"])
