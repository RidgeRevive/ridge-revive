import unittest

import numpy as np

from src.common.contracts import DamageType as D, Severity as S, RestorationRequest, RestorationResult
from src.restoration.morphology import (
    close_mask,
    dilate_mask,
    erode_mask,
    open_mask,
    refine_foreground,
)


def reference_dilate(mask, k):
    r = k // 2
    h, w = mask.shape
    return np.array([[mask[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].any()
                      for x in range(w)] for y in range(h)])


def reference_erode(mask, k):
    # Only in-image footprint pixels count: outside the image is neutral.
    r = k // 2
    h, w = mask.shape
    return np.array([[mask[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].all()
                      for x in range(w)] for y in range(h)])


def square(shape, top, left, size):
    mask = np.zeros(shape, bool)
    mask[top:top + size, left:left + size] = True
    return mask


class BinaryMorphology(unittest.TestCase):
    def test_exact_erosion_and_dilation(self):
        mask = square((9, 9), 2, 2, 5)
        np.testing.assert_array_equal(erode_mask(mask, 3), square((9, 9), 3, 3, 3))
        np.testing.assert_array_equal(erode_mask(mask, 5), square((9, 9), 4, 4, 1))
        self.assertFalse(erode_mask(mask, 7).any())
        np.testing.assert_array_equal(dilate_mask(mask, 3), square((9, 9), 1, 1, 7))
        point = square((7, 7), 3, 3, 1)
        np.testing.assert_array_equal(dilate_mask(point, 5), square((7, 7), 1, 1, 5))
        np.testing.assert_array_equal(erode_mask(mask, 1), mask)

    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        for shape in ((1, 1), (1, 6), (5, 1), (9, 12), (15, 10)):
            for ratio in (0.2, 0.5, 0.8):
                mask = rng.random(shape) < ratio
                for k in (1, 3, 5, 7):
                    erode = reference_erode(mask, k)
                    dilate = reference_dilate(mask, k)
                    np.testing.assert_array_equal(erode_mask(mask, k), erode)
                    np.testing.assert_array_equal(dilate_mask(mask, k), dilate)
                    np.testing.assert_array_equal(open_mask(mask, k), reference_dilate(erode, k))
                    np.testing.assert_array_equal(close_mask(mask, k), reference_erode(dilate, k))

    def test_opening_removes_specks(self):
        mask = square((12, 12), 2, 2, 5)
        mask[10, 10] = True  # isolated speck
        out = open_mask(mask, 3)
        np.testing.assert_array_equal(out, square((12, 12), 2, 2, 5))

    def test_closing_fills_gaps(self):
        mask = square((12, 12), 2, 2, 7)
        mask[5, 5] = False  # pinhole
        mask[2:9, 4] = False  # one-pixel slit
        out = close_mask(mask, 3)
        np.testing.assert_array_equal(out, square((12, 12), 2, 2, 7))

    def test_border_is_neutral(self):
        full = np.ones((6, 7), bool)
        for k in (3, 5):
            self.assertTrue(erode_mask(full, k).all())
            self.assertTrue(close_mask(full, k).all())
            self.assertTrue(open_mask(full, k).all())
        # A region touching the border erodes only from its inner edges.
        mask = np.zeros((6, 6), bool)
        mask[:3, :3] = True
        np.testing.assert_array_equal(erode_mask(mask, 3), square((6, 6), 0, 0, 2))
        self.assertFalse(dilate_mask(np.zeros((4, 4), bool), 5).any())

    def test_algebraic_properties(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            mask = rng.random((14, 11)) < 0.5
            for k in (3, 5):
                opened, closed = open_mask(mask, k), close_mask(mask, k)
                self.assertFalse((opened & ~mask).any())  # anti-extensive
                self.assertFalse((mask & ~closed).any())  # extensive
                np.testing.assert_array_equal(open_mask(opened, k), opened)  # idempotent
                np.testing.assert_array_equal(close_mask(closed, k), closed)
                np.testing.assert_array_equal(erode_mask(mask, k), ~dilate_mask(~mask, k))

    def test_inputs_not_modified_and_outputs_independent(self):
        mask = square((8, 8), 1, 1, 4)
        mask.flags.writeable = False
        before = mask.copy()
        for function in (erode_mask, dilate_mask, open_mask, close_mask):
            out = function(mask, 3)
            self.assertEqual((out.shape, out.dtype), ((8, 8), np.bool_))
            self.assertTrue(out.flags.writeable)
            self.assertFalse(np.shares_memory(out, mask))
            np.testing.assert_array_equal(mask, before)
            view = before[::-1, ::2]
            np.testing.assert_array_equal(function(view, 3), function(np.ascontiguousarray(view), 3))

    def test_invalid_inputs(self):
        for function in (erode_mask, dilate_mask, open_mask, close_mask):
            with self.assertRaises(TypeError):
                function(np.zeros((3, 3), np.uint8), 3)
            with self.assertRaises(TypeError):
                function([[True]], 3)
            for shape in ((0, 3), (3,), (2, 2, 2)):
                with self.assertRaises(ValueError):
                    function(np.zeros(shape, bool), 3)
            for k in (0, 2, -1):
                with self.assertRaises(ValueError):
                    function(np.zeros((3, 3), bool), k)
            with self.assertRaises(TypeError):
                function(np.zeros((3, 3), bool), 3.0)


class RefineForeground(unittest.TestCase):
    def test_fills_holes_and_removes_specks(self):
        foreground = square((20, 20), 4, 4, 10)
        foreground[8, 8] = False
        foreground[17, 17] = True  # interior speck
        out = refine_foreground(foreground, np.zeros((20, 20), bool), 3)
        np.testing.assert_array_equal(out, square((20, 20), 4, 4, 10))

    def test_never_restores_excluded_pixels(self):
        foreground = square((20, 20), 4, 4, 10)
        exclusion = np.zeros((20, 20), bool)
        exclusion[8, 8] = True  # a hole closing would fill
        exclusion[4:14, 4] = True  # excluded edge column
        foreground &= ~exclusion
        out = refine_foreground(foreground, exclusion, 3)
        self.assertFalse(out[exclusion].any())
        expected = square((20, 20), 4, 4, 10) & ~exclusion
        np.testing.assert_array_equal(out, expected)

    def test_random_masks_match_reference(self):
        # Reference: excluded pixels act like the border, False for dilation
        # and True for erosion, and are cleared after every primitive.
        rng = np.random.default_rng(2)
        for _ in range(30):
            foreground = rng.random((16, 16)) < 0.6
            exclusion = rng.random((16, 16)) < 0.2
            allowed = ~exclusion
            dilate = lambda m: reference_dilate(m & allowed, 5) & allowed
            erode = lambda m: reference_erode(m | exclusion, 5) & allowed
            expected = dilate(erode(erode(dilate(foreground & allowed))))
            out = refine_foreground(foreground, exclusion, 5)
            self.assertFalse(out[exclusion].any())
            np.testing.assert_array_equal(out, expected)

    def test_excluded_foreground_cannot_spread(self):
        # Regression: a 3x3 foreground block whose left two columns are excluded
        # used to survive the opening, keeping the one-pixel-wide eligible
        # column (5..7, 7). Without the excluded support it is a thin sliver.
        foreground = np.zeros((14, 14), bool)
        exclusion = np.zeros((14, 14), bool)
        foreground[5:8, 5:8] = True  # caller left excluded pixels as foreground
        exclusion[5:8, 5:7] = True
        out = refine_foreground(foreground, exclusion, 3)
        self.assertFalse(out.any())
        np.testing.assert_array_equal(out, refine_foreground(foreground & ~exclusion, exclusion, 3))

    def test_excluded_values_never_influence_eligible_output(self):
        rng = np.random.default_rng(3)
        for _ in range(40):
            foreground = rng.random((18, 15)) < 0.55
            exclusion = rng.random((18, 15)) < 0.25
            expected = refine_foreground(foreground & ~exclusion, exclusion, 3)
            for variant in (foreground | exclusion, foreground ^ exclusion):
                np.testing.assert_array_equal(refine_foreground(variant, exclusion, 3), expected)

    def test_exclusions_do_not_carve_eligible_foreground(self):
        # Excluded pixels are neutral for erosion, like the image border.
        foreground = square((16, 16), 3, 3, 10)
        exclusion = np.zeros((16, 16), bool)
        exclusion[7, 7] = True
        exclusion[3:13, 3] = True
        out = refine_foreground(foreground, exclusion, 5)
        np.testing.assert_array_equal(out, foreground & ~exclusion)

    def test_invalid_inputs_and_immutability(self):
        foreground = square((6, 6), 1, 1, 3)
        exclusion = np.zeros((6, 6), bool)
        with self.assertRaises(ValueError):
            refine_foreground(foreground, exclusion[:5])
        with self.assertRaises(TypeError):
            refine_foreground(foreground.astype(np.uint8), exclusion)
        with self.assertRaises(TypeError):
            refine_foreground(foreground, exclusion.astype(np.uint8))
        with self.assertRaises(ValueError):
            refine_foreground(foreground, exclusion, 4)
        before = foreground.copy()
        out = refine_foreground(foreground, exclusion)
        np.testing.assert_array_equal(foreground, before)
        self.assertFalse(np.shares_memory(out, foreground))

    def test_contract_compatibility(self):
        image = np.full((16, 16), 100, np.uint8)
        damage = np.zeros(image.shape, bool)
        damage[7, 2:14] = True
        request = RestorationRequest(image, D.SCRATCH, S.MILD, damage, np.zeros(image.shape, bool))
        foreground = square((16, 16), 2, 2, 12)
        out = refine_foreground(foreground, request.exclusion_mask, 3)
        self.assertFalse(out[request.exclusion_mask].any())
        result = RestorationResult(request, image, ~out)
        np.testing.assert_array_equal(result.matching_mask(), out)
        np.testing.assert_array_equal(result.restored, image)


if __name__ == "__main__":
    unittest.main()
