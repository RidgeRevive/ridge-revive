"""Selection uses validation labels only, with an explicit no-gate baseline."""
import unittest
from unittest.mock import patch

from scripts.check_confidence_gate import select_threshold


class GateSelectionTests(unittest.TestCase):
    def select(self, scores):
        records = object()

        def stats(option, subset):
            self.assertIs(subset, records)
            return {"accuracy": scores[option]}

        with patch("scripts.check_confidence_gate.label_stats", side_effect=stats):
            return select_threshold(lambda t: t, records, candidates=(0.7, 0.5))

    def test_baseline_wins(self):
        winner, rows = self.select({None: .7275, .5: .71875, .7: .67875})
        self.assertIsNone(winner)
        self.assertEqual([t for t, _ in rows], [None, .5, .7])

    def test_ties_prefer_baseline_then_smaller_threshold(self):
        self.assertIsNone(self.select({None: .8, .5: .8, .7: .8})[0])
        self.assertEqual(self.select({None: .6, .5: .8, .7: .8})[0], .5)
