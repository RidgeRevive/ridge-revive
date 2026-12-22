import unittest

import numpy as np

from src.classification.inference import prediction_with_localizer
from src.common.contracts import DamageType as D, Severity as S


class RecordingLocalizer:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def localize(self, image, damage_type, severity):
        self.calls.append((image, damage_type, severity))
        return self.result


class LocalizedInferenceTests(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(80, dtype=np.uint8).reshape(8, 10)

    def test_localized_scratch_keeps_verified_pixels_matchable(self):
        mask = np.zeros(self.image.shape, dtype=np.bool_)
        mask[2:5, 4:7] = True
        localizer = RecordingLocalizer(mask)

        prediction = prediction_with_localizer(
            self.image, D.SCRATCH, S.MODERATE, 0.91, localizer
        )

        np.testing.assert_array_equal(prediction.damage_mask, mask)
        np.testing.assert_array_equal(prediction.exclusion_mask, mask)
        self.assertFalse(prediction.exclusion_mask.all())
        self.assertEqual(localizer.calls, [(self.image, D.SCRATCH, S.MODERATE)])

    def test_missing_localization_keeps_conservative_fallback(self):
        localizer = RecordingLocalizer(None)
        prediction = prediction_with_localizer(
            self.image, D.PARTIAL_MISSING, S.SEVERE, 0.8, localizer
        )
        self.assertIsNone(prediction.damage_mask)
        self.assertTrue(prediction.exclusion_mask.all())

    def test_recoverable_damage_uses_localized_mask_without_excluding_it(self):
        mask = np.zeros(self.image.shape, dtype=np.bool_)
        mask[1:4, 2:6] = True
        prediction = prediction_with_localizer(
            self.image, D.NOISE, S.MILD, 0.75, RecordingLocalizer(mask)
        )
        np.testing.assert_array_equal(prediction.damage_mask, mask)
        self.assertFalse(prediction.exclusion_mask.any())

    def test_clean_does_not_call_localizer(self):
        localizer = RecordingLocalizer(np.ones(self.image.shape, dtype=np.bool_))
        prediction = prediction_with_localizer(
            self.image, D.CLEAN, S.NONE, 0.99, localizer
        )
        self.assertEqual(localizer.calls, [])
        self.assertIsNone(prediction.damage_mask)
        self.assertFalse(prediction.exclusion_mask.any())

    def test_invalid_localizer_mask_is_rejected(self):
        bad_masks = (
            np.zeros((2, 2), dtype=np.bool_),
            np.zeros(self.image.shape, dtype=np.uint8),
        )
        for mask in bad_masks:
            with self.subTest(shape=mask.shape, dtype=mask.dtype):
                with self.assertRaises((TypeError, ValueError)):
                    prediction_with_localizer(
                        self.image, D.SCRATCH, S.MILD, 0.7, RecordingLocalizer(mask)
                    )


if __name__ == "__main__":
    unittest.main()
