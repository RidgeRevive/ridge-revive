import unittest

import numpy as np

from src.common.contracts import DamageType as D, Severity as S, RestorationRequest, RestorationResult
from src.restoration.masking import expand_exclusion_mask


def reference(mask, kernel_size):
    """Brute-force dilation: excluded if any excluded pixel is within r rows and columns."""
    r = kernel_size // 2
    h, w = mask.shape
    out = np.zeros_like(mask)
    for y in range(h):
        for x in range(w):
            out[y, x] = mask[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].any()
    return out


def point(shape, y, x):
    mask = np.zeros(shape, bool)
    mask[y, x] = True
    return mask


class ExpandExclusionMask(unittest.TestCase):
    def test_kernel_1_is_identity_copy(self):
        mask = point((4, 5), 1, 2)
        out = expand_exclusion_mask(mask, 1)
        np.testing.assert_array_equal(out, mask)
        self.assertFalse(np.shares_memory(out, mask))

    def test_3x3_exact(self):
        out = expand_exclusion_mask(point((5, 5), 2, 2), 3)
        expected = np.zeros((5, 5), bool)
        expected[1:4, 1:4] = True
        np.testing.assert_array_equal(out, expected)

    def test_5x5_exact(self):
        out = expand_exclusion_mask(point((7, 9), 3, 4), 5)
        expected = np.zeros((7, 9), bool)
        expected[1:6, 2:7] = True
        np.testing.assert_array_equal(out, expected)
        self.assertEqual(int(out.sum()), 25)

    def test_boundaries_and_corners(self):
        out = expand_exclusion_mask(point((6, 6), 0, 0), 5)
        expected = np.zeros((6, 6), bool)
        expected[:3, :3] = True
        np.testing.assert_array_equal(out, expected)

        out = expand_exclusion_mask(point((6, 6), 5, 5), 3)
        expected = np.zeros((6, 6), bool)
        expected[4:, 4:] = True
        np.testing.assert_array_equal(out, expected)

        out = expand_exclusion_mask(point((5, 6), 0, 3), 3)  # top edge
        expected = np.zeros((5, 6), bool)
        expected[:2, 2:5] = True
        np.testing.assert_array_equal(out, expected)

    def test_border_is_not_excluded(self):
        # Constant zero border: an empty mask stays empty near the edges.
        out = expand_exclusion_mask(np.zeros((3, 4), bool), 5)
        self.assertFalse(out.any())

    def test_preserves_existing_exclusions(self):
        rng = np.random.default_rng(3)
        mask = rng.random((12, 15)) < 0.1
        for k in (1, 3, 5, 7):
            out = expand_exclusion_mask(mask, k)
            self.assertTrue(out[mask].all())

    def test_matches_brute_force_reference(self):
        rng = np.random.default_rng(11)
        for shape in ((1, 1), (1, 7), (6, 1), (9, 13), (16, 10)):
            for ratio in (0.05, 0.3):
                mask = rng.random(shape) < ratio
                for k in (1, 3, 5, 7, 9):
                    np.testing.assert_array_equal(expand_exclusion_mask(mask, k), reference(mask, k))

    def test_sequential_passes(self):
        mask = point((11, 11), 5, 5)
        twice = expand_exclusion_mask(expand_exclusion_mask(mask, 3), 3)
        np.testing.assert_array_equal(twice, expand_exclusion_mask(mask, 5))
        expected = np.zeros((11, 11), bool)
        expected[3:8, 3:8] = True
        np.testing.assert_array_equal(twice, expected)

    def test_all_true_and_all_false(self):
        for k in (1, 3, 5):
            self.assertTrue(expand_exclusion_mask(np.ones((4, 6), bool), k).all())
            self.assertFalse(expand_exclusion_mask(np.zeros((4, 6), bool), k).any())

    def test_small_masks(self):
        self.assertEqual(expand_exclusion_mask(np.array([[True]]), 5).tolist(), [[True]])
        self.assertEqual(expand_exclusion_mask(np.array([[False]]), 5).tolist(), [[False]])
        out = expand_exclusion_mask(np.array([[True, False, False, False]]), 3)
        self.assertEqual(out.tolist(), [[True, True, False, False]])

    def test_output_type_and_independence(self):
        mask = point((4, 4), 1, 1)
        before = mask.copy()
        out = expand_exclusion_mask(mask, 3)
        self.assertEqual(out.dtype, np.bool_)
        self.assertEqual(out.shape, mask.shape)
        self.assertTrue(out.flags.writeable)
        self.assertFalse(np.shares_memory(out, mask))
        np.testing.assert_array_equal(mask, before)
        out[:] = False
        np.testing.assert_array_equal(mask, before)

    def test_read_only_input(self):
        mask = point((5, 5), 2, 2)
        mask.flags.writeable = False
        for k in (1, 3):
            out = expand_exclusion_mask(mask, k)
            np.testing.assert_array_equal(out, reference(mask, k))
            self.assertTrue(out.flags.writeable)

    def test_non_contiguous_input(self):
        base = np.zeros((10, 12), bool)
        base[1, 2] = True
        view = base[::-2, ::-3]  # shape (5, 4); base[1, 2] lands at view[4, 3]
        self.assertFalse(view.flags.c_contiguous)
        before = base.copy()
        out = expand_exclusion_mask(view, 3)
        np.testing.assert_array_equal(out, reference(np.ascontiguousarray(view), 3))
        self.assertTrue(out[3:, 2:].all())
        self.assertEqual(int(out.sum()), 4)
        np.testing.assert_array_equal(base, before)
        fortran = np.asfortranarray(point((6, 7), 2, 3))
        np.testing.assert_array_equal(expand_exclusion_mask(fortran, 3), reference(fortran, 3))

    def test_invalid_mask(self):
        with self.assertRaises(TypeError):
            expand_exclusion_mask([[True, False]], 3)
        for dtype in (np.uint8, np.int64, np.float64):
            with self.assertRaises(TypeError):
                expand_exclusion_mask(np.zeros((3, 3), dtype), 3)
        for shape in ((0, 0), (0, 3), (3, 0), (4,), (3, 3, 1)):
            with self.assertRaises(ValueError):
                expand_exclusion_mask(np.zeros(shape, bool), 3)

    def test_invalid_kernel_size(self):
        mask = np.zeros((3, 3), bool)
        for size in (3.0, "3", None, True, np.bool_(True)):
            with self.assertRaises(TypeError):
                expand_exclusion_mask(mask, size)
        for size in (0, -1, -3, 2, 4):
            with self.assertRaises(ValueError):
                expand_exclusion_mask(mask, size)
        np.testing.assert_array_equal(expand_exclusion_mask(mask, np.int64(3)), mask)

    def test_restoration_request_compatibility(self):
        image = np.arange(49, dtype=np.uint8).reshape(7, 7)
        damage = point((7, 7), 3, 3)
        exclusion = point((7, 7), 0, 6)
        request = RestorationRequest(image, D.SCRATCH, S.MILD, damage, exclusion)
        self.assertFalse(request.exclusion_mask.flags.writeable)

        expanded = expand_exclusion_mask(request.exclusion_mask, 3)
        self.assertTrue(expanded[2:5, 2:5].all())
        self.assertTrue(expanded[0:2, 5:7].all())
        self.assertEqual(int(expanded.sum()), 9 + 4)

        filtered = np.full_like(image, 200)
        result = RestorationResult(request, filtered, expanded)
        np.testing.assert_array_equal(result.exclusion_mask, expanded)
        np.testing.assert_array_equal(result.restored[expanded], image[expanded])
        self.assertTrue((result.restored[~expanded] == 200).all())
        self.assertEqual(int(result.matching_mask().sum()), 49 - 13)


if __name__ == "__main__":
    unittest.main()
