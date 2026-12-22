import unittest

from src.matching.summary import markdown, summarize


def row(damage, before, after, skip=""):
    return dict(damage=damage, severity="mild",
                before_detected=before[0], before_matched=before[1], before_similarity=before[2],
                before_skip=skip, after_detected=after[0], after_matched=after[1],
                after_similarity=after[2], after_skip="")


class MatchingSummaryTests(unittest.TestCase):
    def test_means_use_probes_scored_at_both_stages(self):
        rows = [row("noise", (10, 4, 40.0), (12, 6, 60.0)),
                row("noise", (20, 8, 60.0), (22, 10, 80.0)),
                row("noise", (5, None, None), (7, 3, 30.0), skip="Empty eligible region")]
        noise = next(r for r in summarize(rows) if r["damage"] == "noise")
        self.assertEqual((noise["probes"], noise["scored"]), (3, 2))
        self.assertEqual((noise["before_detected"], noise["after_detected"]), (15, 17))
        self.assertEqual((noise["before_matched"], noise["after_matched"]), (6, 8))
        self.assertEqual((noise["before_similarity"], noise["after_similarity"]), (50.0, 70.0))

    def test_groups_without_scored_probes_have_no_numbers(self):
        summary = summarize([row("scratch", (5, None, None), (5, None, None), skip="x")])
        scratch = next(r for r in summary if r["damage"] == "scratch")
        self.assertEqual(scratch["scored"], 0)
        self.assertIsNone(scratch["after_similarity"])
        self.assertIn("| scratch | 0/1 |", markdown(summary))
        self.assertEqual(next(r for r in summary if r["damage"] == "blur")["probes"], 0)


if __name__ == "__main__":
    unittest.main()
