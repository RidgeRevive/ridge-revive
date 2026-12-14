import unittest

import numpy as np

from src.common.contracts import DamageType as D, Severity as S, RestorationRequest, RestorationResult
from src.preprocessing import normalize_image, to_grayscale


def read_only(array):
    array = array.copy()
    array.flags.writeable = False
    return array


class Grayscale(unittest.TestCase):
    def setUp(self):
        # Pure blue, green, red and a mixed pixel in BGR order.
        self.bgr = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [10, 20, 30]]], np.uint8)
        self.expected = np.array([[29, 150, 76, 22]], np.uint8)

    def test_grayscale_input_is_copied(self):
        gray = np.arange(12, dtype=np.uint8).reshape(3, 4)
        out = to_grayscale(gray)
        np.testing.assert_array_equal(out, gray)
        self.assertEqual(out.dtype, np.uint8)
        self.assertFalse(np.shares_memory(out, gray))

    def test_bgr_known_values(self):
        out = to_grayscale(self.bgr)
        self.assertEqual(out.shape, (1, 4))
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(out, self.expected)

    def test_bgra_ignores_alpha(self):
        for alpha in (0, 128, 255):
            bgra = np.concatenate([self.bgr, np.full((1, 4, 1), alpha, np.uint8)], axis=2)
            np.testing.assert_array_equal(to_grayscale(bgra), self.expected)

    def test_preserves_spatial_layout(self):
        bgr = np.zeros((5, 7, 3), np.uint8)
        bgr[3, 6] = 255
        out = to_grayscale(bgr)
        self.assertEqual(out.shape, (5, 7))
        self.assertEqual(out[3, 6], 255)
        self.assertEqual(int(out.sum()), 255)

    def test_input_not_modified(self):
        for image in (self.bgr, np.arange(6, dtype=np.uint8).reshape(2, 3)):
            before = image.copy()
            to_grayscale(image)
            np.testing.assert_array_equal(image, before)

    def test_read_only_input(self):
        for image in (read_only(self.bgr), read_only(self.expected)):
            out = to_grayscale(image)
            self.assertTrue(out.flags.writeable)
            out[0, 0] = 1  # The result must be safely writable.

    def test_output_memory_independent(self):
        for image in (self.bgr, self.expected):
            before = image.copy()
            out = to_grayscale(image)
            self.assertFalse(np.shares_memory(out, image))
            out[:] = 7
            np.testing.assert_array_equal(image, before)

    def test_one_by_one_image(self):
        self.assertEqual(to_grayscale(np.array([[7]], np.uint8)).tolist(), [[7]])
        self.assertEqual(to_grayscale(self.bgr[:, :1]).tolist(), [[29]])
        self.assertEqual(to_grayscale(np.array([[[255, 0, 0, 9]]], np.uint8)).tolist(), [[29]])

    def test_non_contiguous_inputs(self):
        reversed_bgr = self.bgr[:, ::-1]
        self.assertFalse(reversed_bgr.flags.c_contiguous)
        np.testing.assert_array_equal(to_grayscale(reversed_bgr), self.expected[:, ::-1])
        np.testing.assert_array_equal(to_grayscale(np.asfortranarray(self.bgr)), self.expected)
        bgra = np.concatenate([self.bgr, np.zeros((1, 4, 2), np.uint8)], axis=2)[:, :, :4]
        self.assertFalse(bgra.flags.c_contiguous)
        np.testing.assert_array_equal(to_grayscale(bgra), self.expected)
        gray = np.arange(20, dtype=np.uint8).reshape(4, 5)[::-1, ::2]
        out = to_grayscale(gray)
        np.testing.assert_array_equal(out, gray)
        self.assertFalse(np.shares_memory(out, gray))

    def test_invalid_type_and_dtype(self):
        with self.assertRaises(TypeError):
            to_grayscale([[1, 2], [3, 4]])
        for dtype in (np.float32, np.uint16, np.int8, bool):
            with self.assertRaises(TypeError):
                to_grayscale(np.zeros((2, 2), dtype))

    def test_empty_arrays(self):
        for shape in ((0, 0), (0, 4), (3, 0), (0, 4, 3), (2, 2, 0)):
            with self.assertRaises(ValueError):
                to_grayscale(np.zeros(shape, np.uint8))

    def test_invalid_dimensions_and_channels(self):
        for shape in ((4,), (2, 2, 3, 1), (2, 2, 1), (2, 2, 2), (2, 2, 5)):
            with self.assertRaises(ValueError):
                to_grayscale(np.zeros(shape, np.uint8))


class Normalization(unittest.TestCase):
    def setUp(self):
        self.image = np.array([[50, 51, 52, 150]], np.uint8)
        self.mask = np.zeros_like(self.image, bool)

    def test_known_example_and_rounding(self):
        # Scale 255 / 100 = 2.55: 51 -> 2.55 -> 3 and 52 -> 5.1 -> 5.
        out = normalize_image(self.image, self.mask)
        self.assertEqual(out.tolist(), [[0, 3, 5, 255]])

    def test_min_and_max_mapping(self):
        image = np.array([[7, 200], [100, 7]], np.uint8)
        out = normalize_image(image, np.zeros_like(image, bool))
        self.assertEqual(out.min(), 0)
        self.assertEqual(out.max(), 255)
        self.assertEqual(out[0, 0], 0)
        self.assertEqual(out[1, 1], 0)
        self.assertEqual(out[0, 1], 255)

    def test_half_values_round_to_even(self):
        out = normalize_image(np.array([[0, 1, 2]], np.uint8), np.zeros((1, 3), bool))
        self.assertEqual(out.tolist(), [[0, 128, 255]])  # 127.5 -> 128
        out = normalize_image(np.array([[0, 1, 6]], np.uint8), np.zeros((1, 3), bool))
        self.assertEqual(out.tolist(), [[0, 42, 255]])  # 42.5 -> 42

    def test_half_values_not_shifted_by_float_error(self):
        # 25 * (255 / 50) evaluates to 127.49999... and 135 * (255 / 162)
        # to 212.50000...03; the exact values are 127.5 and 212.5.
        for row, expected in (([100, 125, 150], [0, 128, 255]),
                              ([0, 135, 162], [0, 212, 255])):
            image = np.array([row], np.uint8)
            out = normalize_image(image, np.zeros(image.shape, bool))
            self.assertEqual(out.tolist(), [expected])

    def test_one_by_one_image(self):
        image = np.array([[77]], np.uint8)
        for mask in (np.array([[False]]), np.array([[True]])):
            out = normalize_image(image, mask)
            self.assertEqual(out.tolist(), [[77]])
            self.assertFalse(np.shares_memory(out, image))

    def test_non_contiguous_inputs(self):
        base = np.array([[50, 0, 51], [9, 9, 9], [52, 255, 150]], np.uint8)
        mask = np.array([[False, True, False], [True, True, True], [False, True, False]])
        image, view_mask = base[::-2, ::-2], mask[::-2, ::-2]  # [[150, 52], [51, 50]]
        self.assertFalse(image.flags.c_contiguous)
        out = normalize_image(image, view_mask)
        self.assertEqual(out.tolist(), [[255, 5], [3, 0]])
        out = normalize_image(np.asfortranarray(base), np.asfortranarray(mask))
        self.assertEqual(out[mask].tolist(), base[mask].tolist())
        self.assertEqual(out[~mask].tolist(), [0, 3, 5, 255])

    def test_full_range_unchanged(self):
        image = np.arange(256, dtype=np.uint8).reshape(16, 16)
        out = normalize_image(image, np.zeros_like(image, bool))
        np.testing.assert_array_equal(out, image)

    def test_constant_image(self):
        image = np.full((3, 3), 90, np.uint8)
        out = normalize_image(image, np.zeros_like(image, bool))
        np.testing.assert_array_equal(out, image)
        self.assertFalse(np.shares_memory(out, image))

    def test_constant_verified_region(self):
        image = np.array([[40, 40, 0, 255]], np.uint8)
        mask = np.array([[False, False, True, True]])
        np.testing.assert_array_equal(normalize_image(image, mask), image)

    def test_single_verified_pixel(self):
        mask = np.ones_like(self.mask)
        mask[0, 1] = False
        out = normalize_image(self.image, mask)
        np.testing.assert_array_equal(out, self.image)

    def test_all_excluded(self):
        out = normalize_image(self.image, np.ones_like(self.mask))
        np.testing.assert_array_equal(out, self.image)
        self.assertFalse(np.shares_memory(out, self.image))

    def test_partial_exclusion_preserves_excluded_pixels(self):
        image = np.array([[0, 100, 110, 120], [255, 105, 115, 3]], np.uint8)
        mask = np.array([[True, False, False, False], [True, False, False, True]])
        out = normalize_image(image, mask)
        np.testing.assert_array_equal(out[mask], image[mask])
        # Verified range is 100..120, so the scale is 255 / 20 = 12.75.
        self.assertEqual(out[~mask].tolist(), [0, 128, 255, 64, 191])

    def test_excluded_extremes_do_not_affect_statistics(self):
        base = np.array([[100, 110, 120, 130]], np.uint8)
        mask = np.zeros_like(base, bool)
        expected = normalize_image(base, mask)
        image = np.array([[100, 110, 120, 130, 0, 255]], np.uint8)
        mask = np.array([[False] * 4 + [True, True]])
        out = normalize_image(image, mask)
        np.testing.assert_array_equal(out[:, :4], expected)
        self.assertEqual(out[0, 4], 0)
        self.assertEqual(out[0, 5], 255)

    def test_changing_excluded_pixels_keeps_verified_output(self):
        rng = np.random.default_rng(0)
        image = rng.integers(60, 180, (8, 8), dtype=np.uint8)
        mask = np.zeros_like(image, bool)
        mask[2:5, 3:6] = True
        first = normalize_image(image, mask)
        altered = image.copy()
        altered[mask] = rng.integers(0, 256, int(mask.sum()), dtype=np.uint8)
        second = normalize_image(altered, mask)
        np.testing.assert_array_equal(first[~mask], second[~mask])
        np.testing.assert_array_equal(second[mask], altered[mask])

    def test_mask_shape_mismatch(self):
        image = np.zeros((3, 4), np.uint8)
        for shape in ((4, 3), (3, 5), (3, 4, 1), (12,)):
            with self.assertRaises(ValueError):
                normalize_image(image, np.zeros(shape, bool))

    def test_mask_dtype(self):
        for dtype in (np.uint8, np.int64, np.float64):
            with self.assertRaises(TypeError):
                normalize_image(self.image, np.zeros(self.image.shape, dtype))
        with self.assertRaises(TypeError):
            normalize_image(self.image, [[False] * 4])

    def test_invalid_image(self):
        for dtype in (np.float32, np.uint16, bool):
            with self.assertRaises(TypeError):
                normalize_image(self.image.astype(dtype), self.mask)
        with self.assertRaises(TypeError):
            normalize_image(self.image.tolist(), self.mask)
        with self.assertRaises(ValueError):
            normalize_image(np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2, 3), bool))
        with self.assertRaises(ValueError):
            normalize_image(np.zeros((0, 4), np.uint8), np.zeros((0, 4), bool))

    def test_read_only_inputs_and_immutability(self):
        image = read_only(self.image)
        mask = read_only(np.array([[False, False, True, False]]))
        out = normalize_image(image, mask)
        np.testing.assert_array_equal(image, self.image)
        np.testing.assert_array_equal(mask, [[False, False, True, False]])
        self.assertEqual(out.tolist(), [[0, 3, 52, 255]])

        image = self.image.copy()
        mask = self.mask.copy()
        normalize_image(image, mask)
        np.testing.assert_array_equal(image, self.image)
        np.testing.assert_array_equal(mask, self.mask)

    def test_output_shape_dtype_and_independence(self):
        out = normalize_image(self.image, self.mask)
        self.assertEqual(out.shape, self.image.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(out.flags.writeable)
        self.assertFalse(np.shares_memory(out, self.image))
        out[:] = 9
        self.assertEqual(self.image.tolist(), [[50, 51, 52, 150]])

    def test_restoration_request_compatibility(self):
        image = np.array([[0, 100, 120], [110, 255, 105]], np.uint8)
        damage = np.zeros(image.shape, bool)
        damage[0, 0] = True
        exclusion = np.zeros(image.shape, bool)
        exclusion[1, 1] = True
        request = RestorationRequest(image, D.SCRATCH, S.MILD, damage, exclusion)
        self.assertFalse(request.image.flags.writeable)

        out = normalize_image(request.image, request.exclusion_mask)
        excluded = request.exclusion_mask
        np.testing.assert_array_equal(out[excluded], request.image[excluded])
        # Verified pixels 100, 120, 110, 105 span 100..120 (scale 12.75).
        self.assertEqual(out[~excluded].tolist(), [0, 255, 128, 64])

        result = RestorationResult(request, out, np.zeros(image.shape, bool))
        np.testing.assert_array_equal(result.restored, out)


if __name__ == "__main__":
    unittest.main()
