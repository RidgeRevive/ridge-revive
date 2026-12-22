import unittest

from src.matching.dashboard import render_dashboard, summarize
from src.matching.types import MatchResult


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.yes = MatchResult(50)
        self.no = MatchResult(0)
        self.skip = MatchResult(None, skip_reason="No verified region")

    def test_changes_depend_on_label_and_include_threshold(self):
        y, n = self.yes, self.no
        report = summarize([(True, n, y), (False, n, y), (False, y, n),
                            (True, y, n), (True, n, y), (False, n, n)], threshold=50)
        self.assertEqual(report.corrected, 3)
        self.assertEqual(report.introduced, 2)
        self.assertEqual(report.transitions[True, False, True], 2)
        self.assertEqual(report.after.false_accepts, 1)
        self.assertAlmostEqual(report.after.accuracy-report.before.accuracy, 1/6)

    def test_mask_skips_are_not_negative_decisions(self):
        s, y = self.skip, self.yes
        report = summarize([(True, s, y), (False, y, s), (True, s, s), (True, y, y)],
                           threshold=50)
        self.assertEqual((report.scored, report.attempts, report.skipped_both), (1, 4, 1))
        self.assertEqual((report.corrected, report.introduced), (0, 0))
        self.assertIsNone(report.after.far)
        self.assertIn('25.00%', render_dashboard([('Classical', report)]))

    def test_no_scores_and_escaped_title(self):
        for rows in ([], [(False, self.skip, self.skip)]):
            report = summarize(rows, threshold=50)
            self.assertIsNone(report.before.accuracy)
            html = render_dashboard([('<test>', report)])
            self.assertIn('&lt;test&gt;', html)
            self.assertIn('—', html)

    def test_invalid_scores_fail_even_if_opposite_stage_skipped(self):
        with self.assertRaises(ValueError):
            summarize([(True, self.skip, MatchResult(float('nan')))], threshold=50)
