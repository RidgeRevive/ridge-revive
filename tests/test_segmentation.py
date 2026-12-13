import unittest

import numpy as np

from src.common.contracts import DamageType as D, Severity as S, RestorationRequest, RestorationResult
from src.preprocessing.segmentation import segment_foreground


def synthetic_fingerprint(size=64, period=8, seed=0):
    """Sinusoidal ridges inside an ellipse on a slightly noisy flat background."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:size, :size].astype(float)
    ridges = 128 + 60 * np.sin(2 * np.pi * (0.8 * x + 0.6 * y) / period)
    inside = ((x - size / 2) / (size * 0.3)) ** 2 + ((y - size / 2) / (size * 0.4)) ** 2 <= 1
    image = np.where(inside, ridges, 128) + rng.normal(0, 2, (size, size))
    return np.clip(np.rint(image), 0, 255).astype(np.uint8), inside


def reference(image, mask, block, threshold, fraction):
    """Loop-based reference using np.var on each block."""
    h, w = image.shape
    out = np.zeros((h, w), bool)
    for top in range(0, h, block):
        for left in range(0, w, block):
            region = (slice(top, top + block), slice(left, left + block))
            values = image[region][~mask[region]].astype(float)
            area = image[region].size
            if values.size >= 2 and values.size / area >= fraction and values.var() > threshold:
                out[region] = True
    return out & ~mask


def read_only(array):
    array = array.copy()
    array.flags.writeable = False
    return array


class SegmentForeground(unittest.TestCase):
    def test_synthetic_fingerprint(self):
        image, inside = synthetic_fingerprint()
        mask = np.zeros(image.shape, bool)
        foreground = segment_foreground(image, mask, 8, 100.0)
        # Blocks fully inside the ellipse are foreground; corners are background.
        core = np.zeros_like(inside)
        core[16:48, 24:40] = True
        self.assertTrue(foreground[core].all())
        for corner in (foreground[:8, :8], foreground[:8, -8:], foreground[-8:, :8], foreground[-8:, -8:]):
            self.assertFalse(corner.any())
        self.assertGreater(foreground[inside].mean(), 0.85)
        # Every block lying wholly outside the ridge ellipse is background.
        for top in range(0, 64, 8):
            for left in range(0, 64, 8):
                block = (slice(top, top + 8), slice(left, left + 8))
                if not inside[block].any():
                    self.assertFalse(foreground[block].any())

    def test_background_removal(self):
        image, _ = synthetic_fingerprint(seed=1)
        flat = np.full_like(image, 128)
        flat += np.random.default_rng(2).integers(0, 5, image.shape, dtype=np.uint8)
        self.assertFalse(segment_foreground(flat, np.zeros(image.shape, bool), 8).any())

    def test_strict_threshold_on_known_variance(self):
        # Each 2x2 block holds 0, 20, 0, 20: population variance exactly 100.
        image = np.tile(np.array([[0, 20], [0, 20]], np.uint8), (2, 2))
        mask = np.zeros(image.shape, bool)
        self.assertTrue(segment_foreground(image, mask, 2, 99.9).all())
        self.assertFalse(segment_foreground(image, mask, 2, 100.0).any())

    def test_matches_reference(self):
        rng = np.random.default_rng(3)
        for shape in ((1, 1), (5, 7), (16, 16), (23, 41)):
            for block in (2, 4, 8):
                image = rng.integers(0, 256, shape, dtype=np.uint8)
                image[: shape[0] // 2] //= 16  # low-variance half
                mask = rng.random(shape) < 0.3
                for threshold, fraction in ((10.0, 0.5), (300.0, 0.25), (0.0, 1.0)):
                    np.testing.assert_array_equal(
                        segment_foreground(image, mask, block, threshold, fraction),
                        reference(image, mask, block, threshold, fraction))

    def test_insufficient_support_rejected(self):
        image = np.tile(np.array([[0, 255]], np.uint8), (4, 2))  # 4x4, high variance
        mask = np.zeros((4, 4), bool)
        mask.ravel()[:9] = True  # 7 of 16 verified, below 0.5
        self.assertFalse(segment_foreground(image, mask, 4).any())
        mask.ravel()[8] = False  # 8 of 16 verified, exactly 0.5
        self.assertEqual(int(segment_foreground(image, mask, 4).sum()), 8)
        one = np.ones((4, 4), bool)
        one[0, 0] = False  # a single verified pixel has no variance support
        self.assertFalse(segment_foreground(image, one, 4, 0.0, 0.01).any())

    def test_fraction_boundary_is_exact(self):
        # Regression: 0.56 * 100 rounds to 56.000000000000007, which used to
        # reject a block with exactly 56 of 100 pixels verified.
        image = np.tile(np.array([0, 255], np.uint8), (10, 5))
        for verified, expected in ((56, True), (55, False)):
            mask = np.ones((10, 10), bool)
            mask.ravel()[:verified] = False
            out = segment_foreground(image, mask, 10, 100.0, 0.56)
            self.assertEqual(bool(out.any()), expected)
            self.assertEqual(int(out.sum()), verified if expected else 0)
        for fraction, verified in ((0.07, 7), (0.29, 29), (0.57, 57), (0.58, 58)):
            mask = np.ones((10, 10), bool)
            mask.ravel()[:verified] = False
            self.assertTrue(segment_foreground(image, mask, 10, 0.0, fraction).any())

    def test_partial_border_blocks(self):
        # 5x5 with block 4: the right strip has area 4 and the corner area 1.
        image = np.tile(np.array([0, 255, 0, 255, 0], np.uint8), (5, 1))
        image[:, 4] = [0, 255, 0, 255, 0]
        out = segment_foreground(image, np.zeros((5, 5), bool), 4, 100.0)
        self.assertTrue(out[:4, :4].all())
        self.assertTrue(out[:4, 4].all())  # 0, 255, 0, 255 in a 4x1 block
        self.assertFalse(out[4, 4])  # single-pixel block lacks support

    def test_excluded_pixels_never_foreground(self):
        image, _ = synthetic_fingerprint()
        mask = np.zeros(image.shape, bool)
        mask[30:34, 30:34] = True
        out = segment_foreground(image, mask, 8)
        self.assertFalse(out[mask].any())
        self.assertTrue(out[28:30, 28:36].all())  # same block, verified pixels stay

    def test_excluded_values_do_not_affect_result(self):
        image, _ = synthetic_fingerprint(seed=4)
        rng = np.random.default_rng(5)
        mask = rng.random(image.shape) < 0.2
        first = segment_foreground(image, mask, 8)
        for fill in (0, 255):
            altered = image.copy()
            altered[mask] = fill
            np.testing.assert_array_equal(segment_foreground(altered, mask, 8), first)

    def test_constant_tiny_and_fully_excluded(self):
        constant = np.full((20, 20), 200, np.uint8)
        self.assertFalse(segment_foreground(constant, np.zeros((20, 20), bool), 4, 0.0).any())
        tiny = np.array([[0, 255]], np.uint8)
        self.assertTrue(segment_foreground(tiny, np.zeros((1, 2), bool), 2, 0.0).all())
        self.assertFalse(segment_foreground(np.array([[9]], np.uint8), np.array([[False]])).any())
        image, _ = synthetic_fingerprint()
        out = segment_foreground(image, np.ones(image.shape, bool))
        self.assertFalse(out.any())

    def test_output_and_immutability(self):
        image, _ = synthetic_fingerprint()
        mask = np.zeros(image.shape, bool)
        mask[::7, ::5] = True
        image_ro, mask_ro = read_only(image), read_only(mask)
        out = segment_foreground(image_ro, mask_ro, 8)
        self.assertEqual((out.shape, out.dtype), (image.shape, np.bool_))
        self.assertTrue(out.flags.writeable)
        self.assertFalse(np.shares_memory(out, image_ro) or np.shares_memory(out, mask_ro))
        np.testing.assert_array_equal(image_ro, image)
        np.testing.assert_array_equal(mask_ro, mask)
        view, view_mask = image[::-1, ::2], mask[::-1, ::2]
        np.testing.assert_array_equal(
            segment_foreground(view, view_mask, 8),
            reference(np.ascontiguousarray(view), np.ascontiguousarray(view_mask), 8, 100.0, 0.5))

    def test_invalid_inputs(self):
        image = np.zeros((8, 8), np.uint8)
        mask = np.zeros((8, 8), bool)
        with self.assertRaises(TypeError):
            segment_foreground(image.astype(np.float32), mask)
        with self.assertRaises(TypeError):
            segment_foreground(image, mask.astype(np.uint8))
        with self.assertRaises(ValueError):
            segment_foreground(image, mask[:4])
        for block in (2.0, "8", None, True):
            with self.assertRaises(TypeError):
                segment_foreground(image, mask, block)
        for block in (1, 0, -4):
            with self.assertRaises(ValueError):
                segment_foreground(image, mask, block)
        for threshold in (-1.0, float("nan"), float("inf"), 10**400):
            with self.assertRaises(ValueError):
                segment_foreground(image, mask, 4, threshold)
        for threshold in ("1", None, True):
            with self.assertRaises(TypeError):
                segment_foreground(image, mask, 4, threshold)
        for fraction in (0, -0.1, 1.5, float("nan"), -10**400):
            with self.assertRaises(ValueError):
                segment_foreground(image, mask, 4, 100.0, fraction)

    def test_contract_compatibility(self):
        image, _ = synthetic_fingerprint()
        damage = np.zeros(image.shape, bool)
        damage[40:44, 10:50] = True
        for damage_type in D:
            severity = S.NONE if damage_type == D.CLEAN else S.MODERATE
            request = RestorationRequest(image, damage_type, severity, damage, np.zeros(image.shape, bool))
            foreground = segment_foreground(request.image, request.exclusion_mask, 8)
            self.assertFalse(foreground[request.exclusion_mask].any())
            # Background can be excluded from matching through the result.
            result = RestorationResult(request, request.image, ~foreground)
            np.testing.assert_array_equal(result.matching_mask(), foreground)


if __name__ == "__main__":
    unittest.main()
