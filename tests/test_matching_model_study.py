"""Shared cohort and scoring invariants for model comparisons."""
import unittest

import numpy as np

from src.matching import MatchResult
from src.matching.experiments.model_study import predict, select_threshold
from src.matching.protocol import paired_data


class ModelStudyTests(unittest.TestCase):
    def test_same_subset_for_both_stages(self):
        skipped = MatchResult(None, skip_reason="Blocked"), None
        zero = MatchResult(0), np.zeros(6)
        valid = MatchResult(70), np.ones(6)
        labels, stages = paired_data([(True, valid, skipped), (False, skipped, valid),
                                      (False, zero, zero), (True, zero, valid)])
        self.assertEqual(labels, [False, True])
        np.testing.assert_array_equal(stages[0][0], [0, 0])
        np.testing.assert_array_equal(stages[1][0], [0, 70])

    def test_geometry_gate(self):
        class Constant:
            def predict_proba(self, features):
                return np.tile([0.2, 0.8], (len(features), 1))

        scores = np.array([0, 30])
        features = np.zeros((2, 6))
        np.testing.assert_array_equal(predict(None, scores, features), scores)
        np.testing.assert_array_equal(predict(Constant(), scores, features), [0, 80])

    def test_threshold_tie_prefers_fewer_false_accepts(self):
        self.assertEqual(select_threshold([True, False, True, False], [90, 80, 70, 0]), 90)
        with self.assertRaises(ValueError):
            select_threshold([True, False], [0, 0])
