"""Known verification outcomes, including missing and tied scores."""
import unittest

from src.features import ImageFeatures
from src.features.types import ExtractionResult, FeatureSet
from src.matching import (MatchResult, MatchingComparison, MatchingStage,
                          evaluate_comparisons, evaluate_matches)


def trial(score):
    return MatchResult(None, skip_reason="Unavailable") if score is None else MatchResult(score)


def metrics(positive, negative, threshold=50):
    rows = [(True, trial(x)) for x in positive] + [(False, trial(x)) for x in negative]
    return evaluate_matches(iter(rows), threshold=threshold)


def comparison(left, right):
    features = ImageFeatures((), ExtractionResult(FeatureSet((), ())))
    return MatchingComparison(MatchingStage(features, trial(left)),
                              MatchingStage(features, trial(right)), features, 1., 1.)


class EvaluationTests(unittest.TestCase):
    def test_threshold_is_inclusive(self):
        report = metrics([49, 50, 100], [0, 50])
        self.assertEqual((report.false_accepts, report.false_rejects), (1, 1))
        self.assertEqual(report.far, 0.5)
        self.assertEqual(report.frr, 1/3)

    def test_perfect_and_reversed(self):
        perfect = metrics([100, 80], [10, 0])
        self.assertEqual((perfect.auc, perfect.eer), (1, 0))
        reversed_scores = metrics([10, 0], [100, 80])
        self.assertEqual((reversed_scores.auc, reversed_scores.eer), (0, 1))

    def test_ties_are_grouped(self):
        report = metrics([50, 50], [50])
        self.assertEqual(len(report.roc), 2)
        self.assertEqual((report.auc, report.eer), (0.5, 0.5))
        self.assertEqual((report.far, report.frr), (1, 0))

    def test_interpolated_eer(self):
        report = metrics([90, 60, 30], [80, 20])
        self.assertAlmostEqual(report.eer, 0.5)
        self.assertAlmostEqual(report.auc, 4/6)
        self.assertEqual([p.threshold for p in report.roc[1:]], [90, 80, 60, 30, 20])

    def test_skipped_trials_are_not_zero_scores(self):
        report = metrics([None, 0], [None, 0, 100])
        self.assertEqual((report.skipped_genuine, report.skipped_impostor), (1, 1))
        self.assertEqual((report.skip_rate, report.far, report.frr), (0.4, 0.5, 1))

    def test_missing_classes(self):
        report = metrics([10], [None])
        self.assertIsNone(report.far)
        self.assertEqual(report.frr, 1)
        self.assertEqual(report.roc, ())
        self.assertIsNone(report.auc)
        self.assertIsNone(report.eer)
        self.assertIsNone(metrics([], []).skip_rate)
        self.assertEqual(metrics([None], [None]).skip_rate, 1)

    def test_invalid_data(self):
        for value in (-1, 101, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                metrics([value], [])
            with self.assertRaises(ValueError):
                metrics([], [], value)
        with self.assertRaises(TypeError):
            evaluate_matches([("0", trial(5))], threshold=50)
        with self.assertRaises(ValueError):
            evaluate_matches([(True, MatchResult(0, skip_reason="blocked"))], threshold=50)

    def test_paired_comparison_uses_common_subset(self):
        rows = [(True, comparison(20, 90)), (False, comparison(70, 10)),
                (True, comparison(99, None)), (False, comparison(None, None))]
        report = evaluate_comparisons(iter(rows), threshold=50)
        self.assertEqual(report.excluded_pairs, 2)
        self.assertEqual((report.before_skip_rate, report.after_skip_rate), (0.25, 0.5))
        self.assertEqual((report.before.far, report.before.frr), (1, 1))
        self.assertEqual((report.after.far, report.after.frr), (0, 0))
        self.assertEqual((report.before.genuine, report.after.genuine), (1, 1))
