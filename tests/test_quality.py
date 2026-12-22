import math
import unittest

import cv2
import numpy as np

from src.quality.metrics import (
    contrast, coverage, footprint_mask, noise_sigma, psnr, ridge_clarity, sharpness, ssim,
)


def ridges(size=96, period=8):
    """Synthetic fingerprint-like pattern: parallel sinusoidal ridges."""
    x = np.arange(size, dtype=np.float64)
    row = 127.5 + 100 * np.sin(2 * np.pi * x / period)
    return np.tile(row, (size, 1)).round().astype(np.uint8)


def noisy(image, sigma, seed=0):
    rng = np.random.default_rng(seed)
    out = image.astype(np.float64) + rng.normal(0, sigma, image.shape)
    return np.clip(out, 0, 255).round().astype(np.uint8)


ALL = lambda img: np.ones(img.shape, bool)


class FootprintTests(unittest.TestCase):
    def test_border_and_holes_are_eroded(self):
        mask = np.ones((10, 10), bool)
        mask[5, 5] = False
        out = footprint_mask(mask, 1)
        self.assertFalse(out[0].any() or out[-1].any() or out[:, 0].any() or out[:, -1].any())
        self.assertFalse(out[4:7, 4:7].any())
        self.assertTrue(out[2, 2])

    def test_coverage(self):
        mask = np.zeros((4, 4), bool)
        mask[:2] = True
        self.assertEqual(coverage(mask), 0.5)


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.clean = ridges()
        self.mask = ALL(self.clean)

    def test_blur_lowers_sharpness(self):
        blurred = cv2.GaussianBlur(self.clean, (0, 0), 2.0)
        self.assertGreater(sharpness(self.clean, self.mask), sharpness(blurred, self.mask))

    def test_low_contrast_detected(self):
        flat = (self.clean // 4 + 100).astype(np.uint8)
        self.assertGreater(contrast(self.clean, self.mask), contrast(flat, self.mask))

    def test_noise_estimate_tracks_sigma(self):
        flat = np.full((128, 128), 128, np.uint8)
        estimate = noise_sigma(noisy(flat, 10), ALL(flat))
        self.assertAlmostEqual(estimate, 10, delta=1.5)

    def test_noise_estimate_ignores_fine_ridges(self):
        fine = ridges(96, period=3.2)
        self.assertLess(noise_sigma(fine, ALL(fine)), 2.0)
        self.assertAlmostEqual(noise_sigma(noisy(fine, 15), ALL(fine)), 15.0, delta=3.0)

    def test_noise_lowers_ridge_clarity(self):
        self.assertGreater(ridge_clarity(self.clean, self.mask), 0.95)
        self.assertLess(ridge_clarity(noisy(self.clean, 60), self.mask),
                        ridge_clarity(self.clean, self.mask))

    def test_psnr_and_ssim(self):
        self.assertEqual(psnr(self.clean, self.clean, self.mask), math.inf)
        self.assertAlmostEqual(ssim(self.clean, self.clean, self.mask), 1.0, places=6)
        light, heavy = noisy(self.clean, 5), noisy(self.clean, 30)
        self.assertGreater(psnr(self.clean, light, self.mask), psnr(self.clean, heavy, self.mask))
        self.assertGreater(ssim(self.clean, light, self.mask), ssim(self.clean, heavy, self.mask))

    def test_excluded_pixels_do_not_affect_scores(self):
        mask = self.mask.copy()
        mask[:, 60:] = False
        damaged = self.clean.copy()
        damaged[:, 60:] = 0  # damage only inside the excluded region
        for metric in (sharpness, contrast, noise_sigma, ridge_clarity):
            self.assertAlmostEqual(metric(damaged, mask), metric(self.clean, mask), places=9)
        self.assertEqual(psnr(self.clean, damaged, mask), math.inf)
        self.assertAlmostEqual(ssim(self.clean, damaged, mask), 1.0, places=6)

    def test_no_eligible_pixels_raises(self):
        empty = np.zeros(self.clean.shape, bool)
        for metric in (sharpness, contrast, noise_sigma, ridge_clarity):
            with self.assertRaises(ValueError):
                metric(self.clean, empty)
        with self.assertRaises(ValueError):
            ssim(self.clean, self.clean, empty)

    def test_invalid_inputs(self):
        with self.assertRaises(TypeError):
            contrast(self.clean.astype(np.float32), self.mask)
        with self.assertRaises(TypeError):
            contrast(self.clean, self.mask.astype(np.uint8))
        with self.assertRaises(ValueError):
            contrast(self.clean, self.mask[:10])


if __name__ == "__main__":
    unittest.main()
