"""Student 4 feature records and matching eligibility."""
import unittest
from unittest.mock import patch

import numpy as np

from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.features.masking import prepare_masks, valid_centers
from src.features.types import ExtractionResult, FeatureSet, Minutia, MinutiaType


class FeatureMaskTests(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(99, dtype=np.uint8).reshape(9, 11)
        self.excluded = np.zeros_like(self.image, dtype=bool)
        self.extra = self.excluded.copy()

    def result(self, kind=DamageType.NOISE, damage=None):
        request = RestorationRequest(self.image, kind, Severity.MILD, damage, self.excluded)
        return RestorationResult(request, 255 - self.image, self.extra)

    def test_both_images_share_final_eligibility(self):
        self.excluded[2, 3] = True
        self.extra[6, 7] = True
        result = self.result()
        with patch.object(RestorationResult, "matching_mask", return_value=~result.exclusion_mask) as call:
            masks = prepare_masks(result, detector_radius=0, descriptor_radius=0)
            call.assert_called_once()
        np.testing.assert_array_equal(masks.eligible, ~(self.excluded | self.extra))
        np.testing.assert_array_equal(masks.centers, masks.eligible)
        self.assertFalse(masks.eligible.flags.writeable)
        self.assertFalse(masks.centers.flags.writeable)
        self.assertIsNone(masks.skip_reason)

    def test_unknown_or_empty_damage_blocks_matching(self):
        for kind in (DamageType.SCRATCH, DamageType.PARTIAL_MISSING):
            for damage in (None, self.excluded):
                masks = prepare_masks(self.result(kind, damage), detector_radius=0, descriptor_radius=0)
                self.assertFalse(masks.eligible.any())
                self.assertFalse(masks.centers.any())
                self.assertTrue(masks.skip_reason)

    def test_localized_damage_and_both_footprints(self):
        damage = self.excluded.copy()
        damage[2, 2] = True
        for detector, descriptor in ((1, 2), (2, 1)):
            masks = prepare_masks(self.result(DamageType.SCRATCH, damage),
                                  detector_radius=detector, descriptor_radius=descriptor)
            self.assertFalse(masks.eligible[2, 2])
            self.assertFalse(masks.centers[4, 4])
            self.assertTrue(masks.centers[4, 5])
            self.assertFalse(masks.centers[1, 7])

    def test_insufficient_support_is_distinct_from_no_eligibility(self):
        masks = prepare_masks(self.result(), detector_radius=5, descriptor_radius=1)
        self.assertTrue(masks.eligible.all())
        self.assertFalse(masks.centers.any())
        self.assertTrue(masks.skip_reason)

    def test_excluded_values_do_not_change_admissible_patches(self):
        self.extra[4, 5] = True
        first = self.result()
        self.image[self.extra] = 255
        second = self.result()
        a, b = [prepare_masks(r, detector_radius=1, descriptor_radius=2)
                for r in (first, second)]
        np.testing.assert_array_equal(a.centers, b.centers)
        self.assertTrue(a.centers.any())
        for y, x in np.argwhere(a.centers):
            patch_slice = np.s_[y-2:y+3, x-2:x+3]
            for left, right in ((first.request.image, second.request.image),
                                (first.restored, second.restored)):
                np.testing.assert_array_equal(left[patch_slice], right[patch_slice])

    def test_square_support_matches_direct_window_checks(self):
        valid = ~self.excluded
        valid[3, 6] = False
        valid.setflags(write=False)
        for r in (0, 1, 2, 4, 7):
            expected = np.zeros_like(valid)
            for y in range(r, valid.shape[0] - r):
                for x in range(r, valid.shape[1] - r):
                    expected[y, x] = valid[y-r:y+r+1, x-r:x+r+1].all()
            np.testing.assert_array_equal(valid_centers(valid, r), expected)
        np.testing.assert_array_equal(valid_centers(valid_centers(valid, 1), 2),
                                      valid_centers(valid, 3))

    def test_invalid_masks_and_radii(self):
        for mask in (None, self.image, np.zeros((0, 3), bool), np.ones((2, 3, 1), bool)):
            with self.assertRaises((TypeError, ValueError)):
                valid_centers(mask, 1)
        for radius in (-1, 1.5, True):
            with self.assertRaises((TypeError, ValueError)):
                prepare_masks(self.result(), detector_radius=radius, descriptor_radius=2)


class FeatureRecordTests(unittest.TestCase):
    def test_descriptor_alignment(self):
        point = Minutia(4, 3, MinutiaType.ENDING, 0.5, 1.0)
        features = FeatureSet((point,), ((0.1, 0.2),))
        self.assertFalse(ExtractionResult(features).skipped)
        for rows in ((), ((),), ((float("nan"),),)):
            with self.assertRaises(ValueError):
                FeatureSet((point,), rows)
        with self.assertRaises(ValueError):
            FeatureSet((point, point), ((1.0,), (1.0, 2.0)))

    def test_empty_extraction_and_skipped_extraction(self):
        empty = FeatureSet((), ())
        self.assertFalse(ExtractionResult(empty).skipped)
        self.assertTrue(ExtractionResult(None, "No valid centers").skipped)
        with self.assertRaises(ValueError):
            ExtractionResult(None)
        with self.assertRaises(ValueError):
            ExtractionResult(empty, "Skipped")

    def test_invalid_minutiae(self):
        for x, angle, quality in ((-1, 0, 1), (1, np.inf, 1), (1, 0, 1.1)):
            with self.assertRaises(ValueError):
                Minutia(x, 0, MinutiaType.BIFURCATION, angle, quality)
