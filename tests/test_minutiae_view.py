import unittest

import numpy as np

from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.matching.minutiae_view import _EXCLUDED, _panel, render_minutiae


class MinutiaeViewTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((141, 141), 200, np.uint8)
        self.image[40:101:20, 35:106] = 10
        self.empty = np.zeros_like(self.image, bool)

    def result(self, kind=DamageType.NOISE, damage=None, extra=None):
        req = RestorationRequest(self.image, kind, Severity.MILD, damage, self.empty)
        return RestorationResult(req, self.image, self.empty if extra is None else extra)

    def test_lines_do_not_cross_exclusions(self):
        stripe = self.empty.copy()
        stripe[:, 70] = True
        probe = self.result(DamageType.SCRATCH, stripe)
        ref = self.result(extra=stripe)
        rgb = render_minutiae(probe, ref)
        self.assertEqual(rgb.dtype, np.uint8)
        for y in (150, 625):
            for x in (32, 598):
                region, _, valid, _ = _panel(self.image, probe, x, y, 490, 393)
                self.assertFalse(valid[:, 196].any())
                self.assertTrue((rgb[region][~valid] == _EXCLUDED).all())
        np.testing.assert_array_equal(probe.request.image, self.image)

    def test_missing_localization_hides_both_stages(self):
        for kind in (DamageType.SCRATCH, DamageType.PARTIAL_MISSING):
            rgb = render_minutiae(self.result(kind), self.result())
            for y in (150, 625):
                self.assertTrue((rgb[y:y+393, 80:473] == _EXCLUDED).all())

    def test_blocked_reference_is_hidden(self):
        rgb = render_minutiae(self.result(), self.result(extra=~self.empty))
        self.assertTrue((rgb[150:543, 646:1039] == _EXCLUDED).all())

    def test_reject_same_request(self):
        item = self.result()
        with self.assertRaises(ValueError):
            render_minutiae(item, item)
