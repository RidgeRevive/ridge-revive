import unittest
from unittest.mock import patch

import numpy as np

from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.matching.quality_relationship import quality_delta, summarize


class QualityRelationshipTests(unittest.TestCase):
    def test_shared_mask_includes_additional_exclusions(self):
        image = np.zeros((64, 64), np.uint8)
        damage = image == 1
        damage[:, :10] = True
        req = RestorationRequest(image, DamageType.SCRATCH, Severity.MILD, damage, image == 1)
        result = RestorationResult(req, image, damage.T)
        with patch('src.matching.quality_relationship.compare') as compare:
            quality_delta(result)
            np.testing.assert_array_equal(compare.call_args.args[2], ~(damage | damage.T))

    def test_missing_localization_blocks_quality(self):
        image = np.zeros((64, 64), np.uint8)
        req = RestorationRequest(image, DamageType.PARTIAL_MISSING, Severity.MILD, None, image == 1)
        self.assertIsNone(quality_delta(RestorationResult(req, image, image == 1)))

    def test_paired_changes_ties_and_skips(self):
        rows = [dict(quality_delta=x, similarity_delta=-x, before=49, after=49-x,
                     threshold=50, skipped='') for x in (-1, 0, 1)]
        stats = summarize(rows + [dict(skipped='No reference features')])
        self.assertAlmostEqual(stats['pearson'], -1)
        self.assertEqual(stats['to_match'], 1)
        self.assertEqual(stats['skipped'], 1)
        self.assertEqual(stats['quality_flat_similarity_flat'], 1)
        self.assertEqual(stats['quality_up_similarity_down'], 1)
        self.assertIsNone(summarize(rows[1:2]*2)['pearson'])
        self.assertIsNone(summarize([])['pearson'])
