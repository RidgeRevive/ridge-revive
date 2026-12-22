import unittest

from src.matching.damage_performance import breakdown


def trial(a, b, pair='Same', severity='mild'):
    return dict(model='Classical', damage='noise', severity=severity, threshold=50,
                before=a, after=b, pair=pair, skipped='Unavailable' if None in (a,b) else '')


class DamagePerformanceTests(unittest.TestCase):
    def test_asymmetric_skips_and_threshold_ties(self):
        row = breakdown([trial(49, 50), trial(49, 50, 'Different'),
                         trial(None, 100), trial(100, None)])[0]
        self.assertEqual(row['coverage'], .5)
        self.assertEqual((row['corrected'], row['introduced']), (1, 1))
        self.assertEqual((row['after_frr'], row['after_far']), (0, 1))

    def test_empty_group_has_no_rates(self):
        row = breakdown([trial(None, None)])[0]
        self.assertEqual(row['coverage'], 0)
        for key in ('before_accuracy', 'after_frr', 'after_far', 'genuine_mean_delta'):
            self.assertIsNone(row[key])

    def test_totals_pool_trials_and_keep_zero_scores(self):
        rows = breakdown([trial(0, 0), trial(99, 99), trial(0, 51, severity='severe')])
        total, = [r for r in rows if r['damage'] == r['severity'] == 'all']
        self.assertEqual(total['before_frr'], 2/3)
        self.assertEqual(total['after_frr'], 1/3)
        self.assertIsNone(total['after_far'])
