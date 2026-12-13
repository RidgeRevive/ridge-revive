import math
import unittest
from fractions import Fraction

import cv2
import numpy as np

from src.common.contracts import DamageType as D, Severity as S, RestorationRequest, RestorationResult
from src.preprocessing import apply_clahe, equalize_histogram


def reference_clahe(image, mask, clip_limit, grid):
    """Slow loop-based masked CLAHE using exact fractions."""
    h, w = image.shape
    columns, rows = min(grid[0], w), min(grid[1], h)
    luts = {}
    for ty in range(rows):
        for tx in range(columns):
            values = [int(image[y, x]) for y in range(h) for x in range(w)
                      if y * rows // h == ty and x * columns // w == tx and not mask[y, x]]
            if not values:
                luts[ty, tx] = list(range(256))
                continue
            n = len(values)
            hist = [values.count(v) for v in range(256)]
            limit = max(int(clip_limit * n / 256), 1)
            clipped = sum(max(c - limit, 0) for c in hist)
            hist = [min(c, limit) for c in hist]
            batch, residual = divmod(clipped, 256)
            hist = [c + batch for c in hist]
            if residual:
                step = max(256 // residual, 1)
                i = 0
                while i < 256 and residual > 0:
                    hist[i] += 1
                    residual -= 1
                    i += step
            total, lut = 0, []
            for count in hist:
                total += count
                lut.append(round(Fraction(total * 255, n)))
            luts[ty, tx] = lut

    def axis(p, tiles, length):
        f = Fraction(p * tiles, length) - Fraction(1, 2)
        lo = math.floor(f)
        return min(max(lo, 0), tiles - 1), min(max(lo + 1, 0), tiles - 1), f - lo

    out = image.copy()
    for y in range(h):
        for x in range(w):
            if mask[y, x]:
                continue
            v = int(image[y, x])
            y1, y2, wy = axis(y, rows, h)
            x1, x2, wx = axis(x, columns, w)
            top = luts[y1, x1][v] * (1 - wx) + luts[y1, x2][v] * wx
            bottom = luts[y2, x1][v] * (1 - wx) + luts[y2, x2][v] * wx
            out[y, x] = round(top * (1 - wy) + bottom * wy)
    return out


def read_only(array):
    array = array.copy()
    array.flags.writeable = False
    return array


class EqualizeHistogram(unittest.TestCase):
    def test_known_example(self):
        # cdf = [2, 3, 4], cdf_min = 2, n = 4: 1 -> 127.5 -> 128 (half-to-even).
        image = np.array([[0, 0], [1, 2]], np.uint8)
        out = equalize_histogram(image, np.zeros((2, 2), bool))
        self.assertEqual(out.tolist(), [[0, 0], [128, 255]])

    def test_known_example_with_gaps(self):
        # Values 10 x1, 20 x2, 200 x1: cdf 1, 3, 4; cdf_min 1 -> 0, 170, 255.
        image = np.array([[10, 20, 20, 200]], np.uint8)
        out = equalize_histogram(image, np.zeros(image.shape, bool))
        self.assertEqual(out.tolist(), [[0, 170, 170, 255]])

    def test_matches_opencv_without_mask(self):
        rng = np.random.default_rng(1)
        for shape in ((1, 9), (17, 23), (64, 48)):
            image = np.clip(rng.normal(120, 25, shape), 0, 255).astype(np.uint8)
            out = equalize_histogram(image, np.zeros(shape, bool))
            diff = np.abs(out.astype(int) - cv2.equalizeHist(image))
            self.assertLessEqual(int(diff.max()), 1)

    def test_excluded_pixels_ignored(self):
        base = np.array([[10, 20, 20, 200]], np.uint8)
        image = np.array([[10, 20, 20, 200, 0, 255, 255]], np.uint8)
        mask = np.array([[False] * 4 + [True] * 3])
        out = equalize_histogram(image, mask)
        self.assertEqual(out.tolist(), [[0, 170, 170, 255, 0, 255, 255]])
        np.testing.assert_array_equal(out[:, :4], equalize_histogram(base, np.zeros((1, 4), bool)))

    def test_excluded_changes_do_not_affect_verified(self):
        rng = np.random.default_rng(2)
        image = rng.integers(50, 120, (12, 12), dtype=np.uint8)
        mask = rng.random(image.shape) < 0.3
        first = equalize_histogram(image, mask)
        altered = image.copy()
        altered[mask] = rng.integers(0, 256, int(mask.sum()), dtype=np.uint8)
        second = equalize_histogram(altered, mask)
        np.testing.assert_array_equal(first[~mask], second[~mask])
        np.testing.assert_array_equal(second[mask], altered[mask])

    def test_monotonic_and_full_range(self):
        rng = np.random.default_rng(3)
        image = rng.integers(30, 90, (10, 10), dtype=np.uint8)
        out = equalize_histogram(image, np.zeros(image.shape, bool))
        order = np.argsort(image, axis=None, kind="stable")
        self.assertTrue((np.diff(out.ravel()[order].astype(int)) >= 0).all())
        self.assertEqual((out.min(), out.max()), (0, 255))

    def test_degenerate_cases_return_copy(self):
        image = np.array([[5, 9], [200, 7]], np.uint8)
        cases = (
            (np.full((3, 3), 42, np.uint8), np.zeros((3, 3), bool)),  # constant
            (np.array([[13]], np.uint8), np.array([[False]])),  # 1x1
            (image, np.ones((2, 2), bool)),  # all excluded
            (image, np.array([[True, True], [True, False]])),  # one verified pixel
        )
        for img, mask in cases:
            out = equalize_histogram(img, mask)
            np.testing.assert_array_equal(out, img)
            self.assertFalse(np.shares_memory(out, img))

    def test_read_only_and_immutability(self):
        image = read_only(np.array([[0, 0], [1, 2]], np.uint8))
        mask = read_only(np.array([[False, True], [False, False]]))
        out = equalize_histogram(image, mask)
        self.assertEqual(out.tolist(), [[0, 0], [128, 255]])
        self.assertTrue(out.flags.writeable)
        self.assertEqual(image.tolist(), [[0, 0], [1, 2]])
        self.assertEqual(mask.tolist(), [[False, True], [False, False]])

    def test_invalid_inputs(self):
        image = np.zeros((3, 3), np.uint8)
        with self.assertRaises(TypeError):
            equalize_histogram(image.astype(np.float32), np.zeros((3, 3), bool))
        with self.assertRaises(TypeError):
            equalize_histogram(image, np.zeros((3, 3), np.uint8))
        with self.assertRaises(ValueError):
            equalize_histogram(image, np.zeros((3, 4), bool))
        with self.assertRaises(ValueError):
            equalize_histogram(np.zeros((3, 3, 3), np.uint8), np.zeros((3, 3, 3), bool))


class Clahe(unittest.TestCase):
    def test_clipping_known_example(self):
        # n = 16, clip 2.0 -> limit max(int(0.125), 1) = 1. Excess 11 + 3 = 14 is
        # spread one per bin with step 256 // 14 = 18, so hist[0] = 2 and
        # lut[0] = round(2 * 255 / 16) = 32; lut[255] = 255.
        image = np.array([[0] * 4] * 3 + [[255] * 4], np.uint8)
        mask = np.zeros(image.shape, bool)
        out = apply_clahe(image, mask, 2.0, (1, 1))
        self.assertEqual(np.unique(out[:3]).tolist(), [32])
        self.assertEqual(np.unique(out[3]).tolist(), [255])
        # A huge limit disables clipping: lut[0] = round(12 * 255 / 16) = 191.
        out = apply_clahe(image, mask, 1000.0, (1, 1))
        self.assertEqual(np.unique(out[:3]).tolist(), [191])

    def test_redistribution_batch(self):
        # n = 1024 in one bin, clip 2.0 -> limit 8; excess 1016 = 3 * 256 + 248,
        # step 256 // 248 = 1, so bins 0..247 get 3 + 1 counts and bin 100 keeps
        # 8 more. cdf[100] = 101 * 4 + 8 = 412 -> round(412 * 255 / 1024) = 103.
        image = np.full((32, 32), 100, np.uint8)
        out = apply_clahe(image, np.zeros(image.shape, bool), 2.0, (1, 1))
        self.assertEqual(np.unique(out).tolist(), [103])

    def test_matches_opencv_without_mask(self):
        rng = np.random.default_rng(4)
        for (h, w), grid, clip in (((32, 32), (4, 4), 2.0), ((24, 40), (5, 3), 1.0),
                                   ((64, 48), (8, 8), 3.5), ((9, 9), (1, 1), 40.0)):
            image = np.clip(rng.normal(110, 30, (h, w)), 0, 255).astype(np.uint8)
            out = apply_clahe(image, np.zeros((h, w), bool), clip, grid)
            expected = cv2.createCLAHE(clip, grid).apply(image)
            diff = np.abs(out.astype(int) - expected)
            self.assertLessEqual(int(diff.max()), 1)
            self.assertGreater(float((diff == 0).mean()), 0.98)

    def test_matches_reference_with_masks(self):
        # Power-of-two tile sizes keep interpolation weights exact in float64.
        rng = np.random.default_rng(5)
        for (h, w), grid in (((16, 16), (2, 2)), ((8, 16), (4, 2)), ((16, 8), (1, 4))):
            for ratio in (0.0, 0.2, 0.6):
                image = rng.integers(20, 230, (h, w), dtype=np.uint8)
                mask = rng.random((h, w)) < ratio
                for clip in (1.0, 2.0, 8.0):
                    out = apply_clahe(image, mask, clip, grid)
                    np.testing.assert_array_equal(out, reference_clahe(image, mask, clip, grid))

    def test_matches_reference_uneven_tiles(self):
        # Non-dyadic weights such as 1/3 and 1/6 must still match exactly.
        rng = np.random.default_rng(6)
        for (h, w), grid in (((7, 11), (3, 2)), ((5, 13), (4, 3)), ((10, 3), (2, 6)),
                             ((12, 12), (3, 2)), ((18, 4), (4, 4)), ((9, 15), (5, 3))):
            for _ in range(3):
                image = rng.integers(0, 256, (h, w), dtype=np.uint8)
                mask = rng.random((h, w)) < 0.25
                np.testing.assert_array_equal(apply_clahe(image, mask, 2.0, grid),
                                              reference_clahe(image, mask, 2.0, grid))

    def test_exact_half_ties_round_to_even(self):
        # H = 6 with 4 tile rows (rows 0-1, 2, 3-4, 5). Row 4 lies at tile
        # coordinate 4 * 4 / 6 - 1/2 = 2 + 1/6, so it blends 5/6 of tile 2 with
        # 1/6 of tile 3; float64 evaluates these weights inexactly. A huge clip
        # limit disables clipping. Tile 2 (10 pixels, two 10s):
        # lut2[10] = round(2 * 255 / 10) = 51 and lut2[100] = 255. Tile 3 holds
        # only 200s, so lut3[10] = lut3[100] = 0. Hence 5/6 * 51 = 42.5 -> 42
        # and 5/6 * 255 = 212.5 -> 212; float blending gave 43 and 213.
        image = np.array([[5] * 5] * 3 + [[100] * 5, [10, 10, 100, 100, 100], [200] * 5],
                         np.uint8)
        mask = np.zeros(image.shape, bool)
        out = apply_clahe(image, mask, 1000.0, (1, 4))
        self.assertEqual(out[4].tolist(), [42, 42, 212, 212, 212])
        self.assertTrue((out[[0, 1, 2, 3, 5]] == 255).all())
        np.testing.assert_array_equal(out, reference_clahe(image, mask, 1000.0, (1, 4)))
        # Excluding pixels of other tiles must not change these tie results.
        mask[0, :] = True
        mask[5, :2] = True
        out = apply_clahe(image, mask, 1000.0, (1, 4))
        self.assertEqual(out[4].tolist(), [42, 42, 212, 212, 212])

    def test_tile_boundaries_and_interpolation(self):
        # Two tiles: dark left, bright right. Tile centres (x = 4 and 12) use
        # their own LUT only; between them the output blends both LUTs.
        image = np.zeros((4, 16), np.uint8)
        image[:, :8] = np.arange(8) * 2 + 40
        image[:, 8:] = np.arange(8) * 2 + 40
        image[:, 8:] += 100
        mask = np.zeros(image.shape, bool)
        out = apply_clahe(image, mask, 40.0, (2, 1))
        left = apply_clahe(image[:, :8], mask[:, :8], 40.0, (1, 1))
        right = apply_clahe(image[:, 8:], mask[:, 8:], 40.0, (1, 1))
        np.testing.assert_array_equal(out[:, :5], left[:, :5])
        np.testing.assert_array_equal(out[:, 12:], right[:, 4:])
        np.testing.assert_array_equal(out, reference_clahe(image, mask, 40.0, (2, 1)))

    def test_empty_tile_uses_identity(self):
        # Left tile fully excluded, so its LUT is the identity. From the right
        # tile centre (x = 12) onward only the right LUT applies; column 8
        # blends identity and right LUT equally.
        rng = np.random.default_rng(7)
        image = rng.integers(60, 180, (4, 16), dtype=np.uint8)
        mask = np.zeros(image.shape, bool)
        mask[:, :8] = True
        out = apply_clahe(image, mask, 2.0, (2, 1))
        np.testing.assert_array_equal(out[mask], image[mask])
        right = apply_clahe(image[:, 8:], mask[:, 8:], 2.0, (1, 1))
        np.testing.assert_array_equal(out[:, 12:], right[:, 4:])
        np.testing.assert_array_equal(out, reference_clahe(image, mask, 2.0, (2, 1)))

    def test_excluded_changes_do_not_affect_verified(self):
        rng = np.random.default_rng(8)
        image = rng.integers(40, 200, (24, 20), dtype=np.uint8)
        mask = np.zeros(image.shape, bool)
        mask[5:15, 3:9] = True
        mask[0, :] = True
        first = apply_clahe(image, mask, 2.0, (4, 3))
        for fill in (0, 255):
            altered = image.copy()
            altered[mask] = fill
            second = apply_clahe(altered, mask, 2.0, (4, 3))
            np.testing.assert_array_equal(first[~mask], second[~mask])
            np.testing.assert_array_equal(second[mask], altered[mask])

    def test_tiny_and_degenerate_images(self):
        one = np.array([[77]], np.uint8)
        out = apply_clahe(one, np.array([[False]]))
        np.testing.assert_array_equal(out, reference_clahe(one, np.array([[False]]), 2.0, (8, 8)))
        np.testing.assert_array_equal(apply_clahe(one, np.array([[True]])), one)
        row = np.array([[10, 50, 90]], np.uint8)
        np.testing.assert_array_equal(apply_clahe(row, np.zeros((1, 3), bool)),
                                      reference_clahe(row, np.zeros((1, 3), bool), 2.0, (8, 8)))
        image = np.arange(12, dtype=np.uint8).reshape(3, 4)
        out = apply_clahe(image, np.ones((3, 4), bool))
        np.testing.assert_array_equal(out, image)
        self.assertFalse(np.shares_memory(out, image))

    def test_output_properties_and_immutability(self):
        rng = np.random.default_rng(9)
        image = read_only(rng.integers(0, 256, (16, 16), dtype=np.uint8))
        mask = read_only(rng.random((16, 16)) < 0.2)
        before_image, before_mask = image.copy(), mask.copy()
        out = apply_clahe(image, mask, 2.0, (2, 2))
        self.assertEqual((out.shape, out.dtype), ((16, 16), np.uint8))
        self.assertTrue(out.flags.writeable)
        self.assertFalse(np.shares_memory(out, image))
        np.testing.assert_array_equal(image, before_image)
        np.testing.assert_array_equal(mask, before_mask)
        np.testing.assert_array_equal(out[mask], image[mask])
        view = np.asfortranarray(image)[::-1]
        np.testing.assert_array_equal(apply_clahe(view, mask[::-1], 2.0, (2, 2)),
                                      reference_clahe(np.ascontiguousarray(view), mask[::-1], 2.0, (2, 2)))

    def test_invalid_parameters(self):
        image = np.zeros((4, 4), np.uint8)
        mask = np.zeros((4, 4), bool)
        for clip in ("2", None, True):
            with self.assertRaises(TypeError):
                apply_clahe(image, mask, clip)
        for clip in (0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                apply_clahe(image, mask, clip)
        for grid in ((8,), (8, 8, 8), 8, "88"):
            with self.assertRaises(TypeError):
                apply_clahe(image, mask, 2.0, grid)
        for grid in ((2.0, 2), (True, 2)):
            with self.assertRaises(TypeError):
                apply_clahe(image, mask, 2.0, grid)
        for grid in ((0, 2), (2, -1)):
            with self.assertRaises(ValueError):
                apply_clahe(image, mask, 2.0, grid)
        with self.assertRaises(TypeError):
            apply_clahe(image, mask.astype(np.uint8))
        with self.assertRaises(ValueError):
            apply_clahe(image, mask[:3])
        self.assertEqual(apply_clahe(image, mask, 2, [2, 2]).shape, (4, 4))
        self.assertEqual(apply_clahe(image, mask, np.float32(2), (np.int64(2), 2)).shape, (4, 4))

    def test_huge_clip_limit_disables_clipping(self):
        # clip 1e30 used to overflow the int64 bin limit to a negative value,
        # which clamped to 1 and gave 32 instead of 255 here.
        image = np.zeros((4, 4), np.uint8)
        out = apply_clahe(image, np.zeros((4, 4), bool), 1e30, (1, 1))
        self.assertTrue((out == 255).all())

    def test_unrepresentable_clip_limit_raises_value_error(self):
        image = np.zeros((4, 4), np.uint8)
        for clip in (10**400, -10**400):
            with self.assertRaises(ValueError):
                apply_clahe(image, np.zeros((4, 4), bool), clip)

    def test_clip_limits_match_reference(self):
        # Standard limits are unchanged and limits at or above 256 (where the
        # cap applies) still match the uncapped exact reference.
        rng = np.random.default_rng(12)
        image = rng.integers(0, 256, (16, 16), dtype=np.uint8)
        image[:8, :8] = 90  # a peaked tile that clipping affects
        mask = rng.random(image.shape) < 0.2
        for clip in (0.5, 1, 2.0, 4.0, 40, 255.9, 256, 1e6, 1e30):
            np.testing.assert_array_equal(apply_clahe(image, mask, clip, (2, 2)),
                                          reference_clahe(image, mask, clip, (2, 2)))


class ContractCompatibility(unittest.TestCase):
    def test_all_damage_types(self):
        rng = np.random.default_rng(10)
        image = rng.integers(30, 220, (16, 16), dtype=np.uint8)
        damage = np.zeros(image.shape, bool)
        damage[6:9, 2:14] = True
        prior = np.zeros(image.shape, bool)
        prior[0, 0] = True
        for damage_type in D:
            severity = S.NONE if damage_type == D.CLEAN else S.MODERATE
            request = RestorationRequest(image, damage_type, severity, damage, prior)
            excluded = request.exclusion_mask
            for function in (equalize_histogram, apply_clahe):
                out = function(request.image, excluded)
                np.testing.assert_array_equal(out[excluded], request.image[excluded])
                result = RestorationResult(request, out, np.zeros(image.shape, bool))
                np.testing.assert_array_equal(result.restored, out)
            if damage_type in (D.SCRATCH, D.PARTIAL_MISSING):
                self.assertTrue(excluded[damage].all())

    def test_unknown_missing_region_leaves_image_unchanged(self):
        image = np.arange(64, dtype=np.uint8).reshape(8, 8)
        request = RestorationRequest(image, D.PARTIAL_MISSING, S.SEVERE, None,
                                     np.zeros(image.shape, bool))
        for function in (equalize_histogram, apply_clahe):
            np.testing.assert_array_equal(function(request.image, request.exclusion_mask), image)


if __name__ == "__main__":
    unittest.main()
