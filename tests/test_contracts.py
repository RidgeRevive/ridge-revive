import unittest
import numpy as np
from src.common.contracts import DamageType as D, Severity as S, RestorationRequest, RestorationResult


class Contracts(unittest.TestCase):
    def setUp(self):
        self.img = np.zeros((3, 4), np.uint8)
        self.mask = np.zeros_like(self.img, bool)

    def request(self, damage=None):
        return RestorationRequest(self.img, D.PARTIAL_MISSING, S.SEVERE, damage, self.mask)

    def test_union_and_original_pixels(self):
        self.mask[0, 0] = True
        damage = self.mask.copy()
        damage[0, 1] = True
        req = self.request(damage)
        self.mask[:] = False
        self.mask[0, 2] = True
        result = RestorationResult(req, self.img + 99, self.mask)
        self.assertEqual(result.restored[0].tolist(), [0, 0, 0, 99])
        self.assertEqual(result.matching_mask().sum(), 9)

    def test_unknown_missing_region(self):
        for damage in (None, self.mask):
            result = RestorationResult(self.request(damage), self.img + 1, self.mask)
            with self.assertRaises(ValueError):
                result.matching_mask()

    def test_noise_can_be_processed(self):
        req = RestorationRequest(self.img, D.NOISE, S.MILD, ~self.mask, self.mask)
        self.assertTrue(RestorationResult(req, self.img + 1, self.mask).matching_mask().all())

    def test_invalid_arrays(self):
        with self.assertRaises(TypeError):
            self.request(self.img)
        with self.assertRaises(ValueError):
            self.request(self.mask.T)
        with self.assertRaises(TypeError):
            RestorationRequest(self.img.astype(float), D.CLEAN, S.NONE, None, self.mask)
        with self.assertRaises(ValueError):
            RestorationResult(self.request(), self.img.T, self.mask)

    def test_labels(self):
        with self.assertRaises(ValueError):
            RestorationRequest(self.img, D.CLEAN, S.SEVERE, None, self.mask)
