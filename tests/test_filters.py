import unittest

import cv2
import numpy as np

from src.common.contracts import DamageType as D, Severity as S, RestorationRequest, RestorationResult
from src.restoration.filters import gaussian_filter, median_filter
from src.restoration.masking import expand_exclusion_mask


def gaussian_cv(image, k, sigma=0.0):
    return cv2.GaussianBlur(image, (k, k), sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)


def median_cv(image, k):
    return cv2.medianBlur(image, k) if k > 1 else image.copy()


FILTERS = (
    ("gaussian", gaussian_filter, gaussian_cv),
    ("median", median_filter, median_cv),
)


def read_only(array):
    array = array.copy()
    array.flags.writeable = False
    return array


def chebyshev_dilate(mask, radius):
    """Independent mask reference: excluded if within radius rows and columns."""
    out = np.zeros_like(mask)
    for y, x in zip(*np.nonzero(mask)):
        out[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1] = True
    return out


class MaskSafeFilters(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.image = rng.integers(0, 256, (20, 24), dtype=np.uint8)
        self.mask = np.zeros(self.image.shape, bool)
        self.mask[8, 10] = True
        self.mask[0, 23] = True  # corner exclusion

    def test_opencv_equivalence_on_eligible_pixels(self):
        for name, function, reference in FILTERS:
            for k in (1, 3, 5, 7):
                with self.subTest(filter=name, k=k):
                    out, excluded = function(self.image, self.mask, k)
                    expected_mask = chebyshev_dilate(self.mask, k // 2)
                    np.testing.assert_array_equal(excluded, expected_mask)
                    eligible = ~excluded
                    np.testing.assert_array_equal(out[eligible], reference(self.image, k)[eligible])
                    np.testing.assert_array_equal(out[excluded], self.image[excluded])

    def test_gaussian_explicit_sigma(self):
        for sigma in (0.5, 1.0, 2.5, 3):
            out, excluded = gaussian_filter(self.image, self.mask, 5, sigma)
            eligible = ~excluded
            expected = gaussian_cv(self.image, 5, float(sigma))
            np.testing.assert_array_equal(out[eligible], expected[eligible])

    def test_known_values(self):
        # Single bright pixel: the 3x3 median removes it. OpenCV's default 3x3
        # Gaussian kernel is [1/4, 1/2, 1/4] per axis.
        image = np.zeros((5, 5), np.uint8)
        image[2, 2] = 255
        mask = np.zeros((5, 5), bool)
        out, _ = median_filter(image, mask)
        self.assertFalse(out.any())
        out, _ = gaussian_filter(image, mask)
        self.assertEqual(int(out[2, 2]), 64)  # 255 * (1/2)^2 = 63.75 -> 64
        self.assertEqual(int(out[1, 1]), 16)  # 255 * (1/4)^2 = 15.9 -> 16
        self.assertEqual(int(out[0, 0]), 0)

    def test_noise_reduction(self):
        rng = np.random.default_rng(1)
        clean = np.tile(np.linspace(60, 190, 40), (40, 1)).astype(np.uint8)
        mask = np.zeros(clean.shape, bool)
        mask[18:22, 18:22] = True

        noisy = clean.copy()
        salt = rng.random(clean.shape) < 0.08
        noisy[salt] = rng.choice(np.array([0, 255], np.uint8), int(salt.sum()))
        out, excluded = median_filter(noisy, mask, 3)
        eligible = ~excluded
        before = np.abs(noisy[eligible].astype(int) - clean[eligible]).mean()
        after = np.abs(out[eligible].astype(int) - clean[eligible]).mean()
        self.assertLess(after, before / 4)

        noisy = np.clip(clean + rng.normal(0, 15, clean.shape), 0, 255).astype(np.uint8)
        out, excluded = gaussian_filter(noisy, mask, 5)
        eligible = ~excluded
        before = (noisy[eligible].astype(float) - clean[eligible]).std()
        after = (out[eligible].astype(float) - clean[eligible]).std()
        self.assertLess(after, before / 2)

    def test_excluded_changes_do_not_affect_eligible(self):
        for name, function, _ in FILTERS:
            with self.subTest(filter=name):
                first, excluded = function(self.image, self.mask, 5)
                for fill in (0, 255):
                    altered = self.image.copy()
                    altered[self.mask] = fill
                    second, excluded2 = function(altered, self.mask, 5)
                    np.testing.assert_array_equal(excluded2, excluded)
                    np.testing.assert_array_equal(second[~excluded], first[~excluded])
                    np.testing.assert_array_equal(second[excluded], altered[excluded])

    def test_sequential_passes_accumulate(self):
        out1, mask1 = gaussian_filter(self.image, self.mask, 3)
        out2, mask2 = median_filter(out1, mask1, 3)
        np.testing.assert_array_equal(mask1, expand_exclusion_mask(self.mask, 3))
        np.testing.assert_array_equal(mask2, expand_exclusion_mask(self.mask, 5))
        self.assertTrue(mask2[self.mask].all())
        # Each pass restores its own input at exclusions; original exclusions
        # therefore keep the original image values through every pass.
        np.testing.assert_array_equal(out2[mask2], out1[mask2])
        np.testing.assert_array_equal(out2[mask1], self.image[mask1])
        eligible = ~mask2
        np.testing.assert_array_equal(out2[eligible], median_cv(gaussian_cv(self.image, 3), 3)[eligible])

    def test_boundaries_use_replicate(self):
        # A vertical step at the left edge: replicate keeps column 0 at its value,
        # while a constant-zero border would darken it.
        image = np.full((6, 6), 200, np.uint8)
        image[:, 3:] = 50
        mask = np.zeros(image.shape, bool)
        for name, function, reference in FILTERS:
            with self.subTest(filter=name):
                out, excluded = function(image, mask, 3)
                self.assertFalse(excluded.any())
                np.testing.assert_array_equal(out, reference(image, 3))
                self.assertTrue((out[:, 0] == 200).all())
                self.assertTrue((out[:, 5] == 50).all())

    def test_edge_exclusion_expands_without_wrapping(self):
        mask = np.zeros((6, 7), bool)
        mask[0, 0] = True
        for _, function, _ in FILTERS:
            _, excluded = function(np.zeros((6, 7), np.uint8), mask, 5)
            expected = np.zeros((6, 7), bool)
            expected[:3, :3] = True
            np.testing.assert_array_equal(excluded, expected)

    def test_tiny_and_fully_excluded(self):
        for _, function, reference in FILTERS:
            one = np.array([[77]], np.uint8)
            out, excluded = function(one, np.array([[False]]), 3)
            self.assertEqual((out.tolist(), excluded.tolist()), ([[77]], [[False]]))
            row = np.array([[10, 200, 30]], np.uint8)
            out, _ = function(row, np.zeros((1, 3), bool), 5)
            np.testing.assert_array_equal(out, reference(row, 5))
            out, excluded = function(self.image, np.ones(self.image.shape, bool), 3)
            np.testing.assert_array_equal(out, self.image)
            self.assertTrue(excluded.all())
            # A single central exclusion in a 5x5 image with a 9x9 kernel excludes all.
            mask = np.zeros((5, 5), bool)
            mask[2, 2] = True
            image = np.arange(25, dtype=np.uint8).reshape(5, 5)
            out, excluded = function(image, mask, 9)
            self.assertTrue(excluded.all())
            np.testing.assert_array_equal(out, image)

    def test_read_only_non_contiguous_and_immutability(self):
        for _, function, reference in FILTERS:
            image, mask = read_only(self.image), read_only(self.mask)
            out, excluded = function(image, mask, 3)
            np.testing.assert_array_equal(image, self.image)
            np.testing.assert_array_equal(mask, self.mask)
            for array in (out, excluded):
                self.assertTrue(array.flags.writeable)
                self.assertFalse(np.shares_memory(array, image))
                self.assertFalse(np.shares_memory(array, mask))
            self.assertEqual((out.shape, out.dtype, excluded.dtype),
                             (self.image.shape, np.uint8, np.bool_))

            view, view_mask = self.image[::-1, ::2], self.mask[::-1, ::2]
            out, excluded = function(view, view_mask, 3)
            expected = reference(np.ascontiguousarray(view), 3)
            np.testing.assert_array_equal(out[~excluded], expected[~excluded])
            np.testing.assert_array_equal(out[excluded], view[excluded])

            image, mask = self.image.copy(), self.mask.copy()
            function(image, mask, 3)
            np.testing.assert_array_equal(image, self.image)
            np.testing.assert_array_equal(mask, self.mask)

    def test_invalid_inputs(self):
        for _, function, _ in FILTERS:
            with self.assertRaises(TypeError):
                function(self.image.astype(np.float32), self.mask)
            with self.assertRaises(TypeError):
                function(self.image, self.mask.astype(np.uint8))
            with self.assertRaises(ValueError):
                function(self.image, self.mask.T)
            with self.assertRaises(ValueError):
                function(np.zeros((3, 3, 3), np.uint8), np.zeros((3, 3, 3), bool))
            for k in (0, -3, 2, 4):
                with self.assertRaises(ValueError):
                    function(self.image, self.mask, k)
            for k in (3.0, "3", None, True):
                with self.assertRaises(TypeError):
                    function(self.image, self.mask, k)
        for sigma in (-0.1, float("nan"), float("inf"), float("-inf"), np.float64(-1)):
            with self.assertRaises(ValueError):
                gaussian_filter(self.image, self.mask, 3, sigma)
        for sigma in ("1", None, True):
            with self.assertRaises(TypeError):
                gaussian_filter(self.image, self.mask, 3, sigma)

    def test_unrepresentable_sigma_raises_value_error(self):
        # Python ints beyond float range used to escape as OverflowError.
        for sigma in (10**400, -10**400):
            with self.assertRaises(ValueError):
                gaussian_filter(self.image, self.mask, 3, sigma)
        out, _ = gaussian_filter(self.image, self.mask, 3, 2)  # small ints still work
        eligible = ~expand_exclusion_mask(self.mask, 3)
        np.testing.assert_array_equal(out[eligible], gaussian_cv(self.image, 3, 2.0)[eligible])

    def test_contract_compatibility(self):
        damage = np.zeros(self.image.shape, bool)
        damage[5, 3:20] = True
        for damage_type in D:
            severity = S.NONE if damage_type == D.CLEAN else S.MILD
            request = RestorationRequest(self.image, damage_type, severity, damage, self.mask)
            for _, function, _ in FILTERS:
                out, excluded = function(request.image, request.exclusion_mask, 3)
                result = RestorationResult(request, out, excluded)
                np.testing.assert_array_equal(result.exclusion_mask, excluded)
                np.testing.assert_array_equal(result.restored, out)
                np.testing.assert_array_equal(result.restored[excluded], self.image[excluded])
                if damage_type in (D.SCRATCH, D.PARTIAL_MISSING):
                    self.assertTrue(excluded[4:7, 2:21].all())

    def test_unknown_missing_region_blocks_matching(self):
        request = RestorationRequest(self.image, D.PARTIAL_MISSING, S.SEVERE, None, self.mask)
        for _, function, _ in FILTERS:
            out, excluded = function(request.image, request.exclusion_mask, 3)
            np.testing.assert_array_equal(out, self.image)
            with self.assertRaises(ValueError):
                RestorationResult(request, out, excluded).matching_mask()


if __name__ == "__main__":
    unittest.main()
