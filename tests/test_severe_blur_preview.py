import unittest

import numpy as np

from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.restoration.severe_preview import estimate_severe_blur


class SevereBlurPreviewTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((96, 103))
        self.image = np.where(((x + y) % 8) < 4, 35, 210).astype(np.uint8)
        self.mask = ((x - 51) ** 2 / 24 ** 2 + (y - 48) ** 2 / 25 ** 2) < 1

    def test_missing_mask_does_not_synthesize(self):
        estimate, method, reason = estimate_severe_blur(self.image, None)
        self.assertIsNone(estimate)
        self.assertEqual(method, "none")
        self.assertIn("No damage mask", reason)

    def test_estimate_writes_only_inside_damage_mask(self):
        estimate, method, reason = estimate_severe_blur(self.image, self.mask)
        self.assertIsNotNone(estimate)
        self.assertIsNone(reason)
        np.testing.assert_array_equal(estimate[~self.mask], self.image[~self.mask])
        self.assertIn(method, ("learned deblur.pt", "ridge reconstruction fallback"))

    def test_preview_does_not_change_restoration_contract(self):
        request = RestorationRequest(self.image, DamageType.BLUR, Severity.SEVERE,
                                     self.mask, np.zeros(self.image.shape, bool))
        restored = RestorationResult(request, self.image, np.zeros(self.image.shape, bool))
        before = restored.restored.copy(), restored.exclusion_mask.copy()
        estimate_severe_blur(request.image, request.damage_mask)
        np.testing.assert_array_equal(restored.restored, before[0])
        np.testing.assert_array_equal(restored.exclusion_mask, before[1])


if __name__ == "__main__":
    unittest.main()
