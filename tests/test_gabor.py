import math
import unittest

import cv2
import numpy as np

from src.common.contracts import DamageType as D, Severity as S, RestorationRequest, RestorationResult
from src.restoration.gabor import estimate_orientation, gabor_band, gabor_enhance, gabor_kernel


def wave_pattern(wave_deg, size=64, wavelength=9.0, amplitude=60.0):
    """Cosine ridges whose intensity oscillates along wave_deg (x right, y down)."""
    theta = np.deg2rad(wave_deg)
    y, x = np.mgrid[:size, :size]
    return 128 + amplitude * np.cos(2 * np.pi * (x * np.cos(theta) + y * np.sin(theta)) / wavelength)


def angle_error_deg(a, b):
    """Smallest difference between orientations (period 180 degrees)."""
    return np.abs((np.rad2deg(a) - b + 90) % 180 - 90)


def chebyshev_dilate(mask, radius):
    out = np.zeros_like(mask)
    for y, x in zip(*np.nonzero(mask)):
        out[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1] = True
    return out


def read_only(array):
    array = array.copy()
    array.flags.writeable = False
    return array


class Orientation(unittest.TestCase):
    def test_ridge_orientation_accuracy(self):
        # Ridges run perpendicular to the wave direction.
        for wave_deg in (0, 20, 45, 90, 135, 170):
            image = np.rint(wave_pattern(wave_deg)).astype(np.uint8)
            ridge, coherence, invalid = estimate_orientation(image, np.zeros(image.shape, bool))
            core = (slice(16, 48), slice(16, 48))
            self.assertLess(angle_error_deg(ridge[core], (wave_deg + 90) % 180).max(), 1.0)
            self.assertGreater(coherence[core].min(), 0.95)
            self.assertFalse(invalid.any())

    def test_vertical_ridges_known_value(self):
        # Intensity varies along x only: ridges are vertical (pi / 2).
        image = np.rint(wave_pattern(0)).astype(np.uint8)
        ridge, _, _ = estimate_orientation(image, np.zeros(image.shape, bool))
        self.assertAlmostEqual(float(ridge[32, 32]), math.pi / 2, places=6)

    def test_constant_and_tiny_images(self):
        for image in (np.full((20, 20), 77, np.uint8), np.array([[5]], np.uint8),
                      np.array([[0, 255, 0]], np.uint8)):
            mask = np.zeros(image.shape, bool)
            ridge, coherence, invalid = estimate_orientation(image, mask, window_size=5)
            self.assertFalse(invalid.any())
            if image.std() == 0:
                self.assertFalse(coherence.any())
            self.assertTrue(((coherence >= 0) & (coherence <= 1)).all())
            self.assertFalse(np.isnan(ridge).any())

    def test_noise_has_low_coherence(self):
        noise = np.random.default_rng(0).integers(0, 256, (64, 64), dtype=np.uint8)
        _, coherence, _ = estimate_orientation(noise, np.zeros(noise.shape, bool))
        self.assertLess(float(coherence.mean()), 0.3)

    def test_invalid_footprint(self):
        image = np.rint(wave_pattern(30, size=32)).astype(np.uint8)
        mask = np.zeros(image.shape, bool)
        mask[10, 20] = True
        ridge, coherence, invalid = estimate_orientation(image, mask, window_size=7)
        # Gradient radius 1 plus window radius 3.
        np.testing.assert_array_equal(invalid, chebyshev_dilate(mask, 4))
        self.assertTrue(np.isnan(ridge[invalid]).all())
        self.assertFalse(coherence[invalid].any())
        self.assertFalse(np.isnan(ridge[~invalid]).any())

    def test_background_is_not_used(self):
        image = np.rint(wave_pattern(60, size=40)).astype(np.uint8)
        foreground = np.zeros(image.shape, bool)
        foreground[:, :20] = True
        ridge, _, invalid = estimate_orientation(image, np.zeros(image.shape, bool), foreground, 5)
        self.assertTrue(invalid[:, 17:].all())  # within 1 + 2 of the background
        self.assertFalse(invalid[:, :17].any())
        altered = image.copy()
        altered[:, 20:] = 0
        ridge2, _, _ = estimate_orientation(altered, np.zeros(image.shape, bool), foreground, 5)
        np.testing.assert_array_equal(ridge2[:, :17], ridge[:, :17])


class Kernel(unittest.TestCase):
    def test_zero_mean_and_matched_gain(self):
        for theta in (0.0, 0.4, math.pi / 2, 2.5):
            kernel = gabor_kernel(theta, 17, 4.0, 9.0, 1.0)
            self.assertEqual(kernel.shape, (17, 17))
            self.assertAlmostEqual(float(kernel.sum()), 0.0, places=10)
            y, x = np.mgrid[-8:9, -8:9]
            matched = np.cos(2 * np.pi * (x * math.cos(theta) + y * math.sin(theta)) / 9.0)
            self.assertAlmostEqual(float((kernel * matched).sum()), 1.0, places=10)
            # A wave across the tuned one responds much less.
            across = np.cos(2 * np.pi * (-x * math.sin(theta) + y * math.cos(theta)) / 9.0)
            self.assertLess(abs(float((kernel * across).sum())), 0.1)

    def test_invalid_kernel_parameters(self):
        for kwargs in ({"kernel_size": 4}, {"kernel_size": 1}, {"sigma": 0}, {"sigma": -1},
                       {"wavelength": 1.5}, {"gamma": 0}, {"sigma": float("nan")},
                       {"wavelength": 10**400}, {"gamma": -1.0},
                       {"wavelength": 2.9},  # below 3 pixels per period
                       {"wavelength": 12.0},  # 17-pixel kernel spans < 1.5 periods
                       {"wavelength": 100.0, "kernel_size": 151},  # envelope too narrow
                       {"sigma": 0.5}, {"sigma": 1.0}):  # degenerate, mostly a spike
            with self.assertRaises(ValueError):
                gabor_kernel(0.0, **kwargs)
        for kwargs in ({"kernel_size": 17.0}, {"sigma": "4"}, {"gamma": True}):
            with self.assertRaises(TypeError):
                gabor_kernel(0.0, **kwargs)


def noisy_pattern(wave_deg, wavelength, noise, seed, size=96):
    clean = wave_pattern(wave_deg, size, wavelength)
    rng = np.random.default_rng(seed)
    noisy = np.clip(np.rint(clean + rng.normal(0, noise, clean.shape)), 0, 255).astype(np.uint8)
    return clean, noisy


def footprint_radius(kernel_size=17, wavelength=9.0, orientation_window=15, periodicity_window=None):
    if periodicity_window is None:
        periodicity_window = 2 * math.ceil(wavelength) + 1
    return max(1 + orientation_window // 2,
               kernel_size // 2 + periodicity_window // 2 + math.ceil(wavelength))


class GaborEnhance(unittest.TestCase):
    def setUp(self):
        self.clean = wave_pattern(30, size=96)
        self.image = np.rint(self.clean).astype(np.uint8)
        self.mask = np.zeros(self.image.shape, bool)

    def test_clean_pattern_is_preserved(self):
        out, excluded = gabor_enhance(self.image, self.mask)
        self.assertFalse(excluded.any())
        self.assertGreater(float((out != self.image).mean()), 0.5)
        self.assertLess(np.abs(out.astype(float) - self.clean).mean(), 7.0)
        correlation = np.corrcoef(out.ravel(), self.clean.ravel())[0, 1]
        self.assertGreater(correlation, 0.98)

    def test_genuine_periodic_ridges_are_enhanced(self):
        # Periods 7-11 around the tuned 9 with strong noise are still enhanced.
        for seed, (wave_deg, wavelength) in enumerate(((0, 9.0), (45, 7.0), (110, 11.0), (160, 8.0))):
            clean, noisy = noisy_pattern(wave_deg, wavelength, 25, seed)
            out, _ = gabor_enhance(noisy, self.mask)
            changed = out != noisy
            self.assertGreater(float(changed.mean()), 0.5)
            before = np.abs(noisy[changed] - clean[changed]).mean()
            after = np.abs(out[changed].astype(float) - clean[changed]).mean()
            self.assertLess(after, before * 0.6)

    def test_curved_ridges_are_enhanced(self):
        y, x = np.mgrid[:96, :96]
        for centre in ((-20, 110), (48, 140)):
            clean = 128 + 60 * np.cos(2 * np.pi * np.hypot(x - centre[0], y - centre[1]) / 9)
            rng = np.random.default_rng(centre[1])
            noisy = np.clip(np.rint(clean + rng.normal(0, 20, clean.shape)), 0, 255).astype(np.uint8)
            out, _ = gabor_enhance(noisy, self.mask)
            changed = out != noisy
            self.assertGreater(float(changed.mean()), 0.4)
            self.assertLess(np.abs(out[changed] - clean[changed]).mean(),
                            0.6 * np.abs(noisy[changed] - clean[changed]).mean())

    def test_random_step_edges_are_untouched(self):
        # Regression: coherent step edges used to be turned into ringing ridges.
        rng = np.random.default_rng(4)
        y, x = np.mgrid[:96, :96]
        for _ in range(40):
            angle = rng.uniform(0, np.pi)
            offset = rng.uniform(-40, 40)
            side = (x - 48) * np.cos(angle) + (y - 48) * np.sin(angle) > offset
            image = np.where(side, rng.uniform(130, 255), rng.uniform(0, 120))
            image = image + rng.normal(0, rng.choice([0.0, 2.0, 8.0]), image.shape)
            image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
            out, _ = gabor_enhance(image, self.mask)
            np.testing.assert_array_equal(out, image)

    def test_isolated_lines_get_no_artificial_ridges(self):
        y, x = np.mgrid[:96, :96]
        for lines in (np.abs(x - 48) < 2, np.abs(x - 48) < 3, np.abs(np.abs(x - 48) - 4.5) < 2,
                      np.abs((x - 48) * 0.6 + (y - 48) * 0.8) < 2):
            image = np.where(lines, 40, 200).astype(np.uint8)
            out, _ = gabor_enhance(image, self.mask)
            np.testing.assert_array_equal(out, image)

    def test_varied_isolated_lines_including_borders(self):
        rng = np.random.default_rng(629)
        y, x = np.mgrid[-40:40, -40:40]
        for case in range(125):
            angle = rng.uniform(0, np.pi)
            offset = rng.uniform(-37, 37)
            half_width = rng.uniform(0.6, 4)
            distance = x * np.cos(angle) + y * np.sin(angle) + offset
            image = np.where(abs(distance) < half_width, 35, 220).astype(np.uint8)
            with self.subTest(case=case):
                out, _ = gabor_enhance(image, np.zeros_like(image, bool))
                np.testing.assert_array_equal(out, image)

    def test_square_waves_preserve_range_without_new_saturation(self):
        rng = np.random.default_rng(630)
        y, x = np.mgrid[-40:40, -40:40]
        for case in range(125):
            angle = rng.uniform(0, np.pi)
            wavelength = (3.0, 9.0, 11.3)[case % 3]
            phase = rng.uniform(0, 2 * np.pi)
            distance = x * np.cos(angle) + y * np.sin(angle)
            wave = np.cos(2 * np.pi * distance / wavelength + phase)
            image = np.where(wave > 0, 246, 10).astype(np.uint8)
            with self.subTest(case=case):
                out, _ = gabor_enhance(image, np.zeros_like(image, bool), wavelength=wavelength)
                self.assertGreaterEqual(out.min(), 10)
                self.assertLessEqual(out.max(), 246)
                self.assertTrue((out != image).any())

    def test_bilateral_cycles_require_real_samples(self):
        image = np.rint(wave_pattern(0, size=96)).astype(np.uint8)
        out, excluded = gabor_enhance(image, self.mask)
        self.assertFalse(excluded.any())
        np.testing.assert_array_equal(out[:, :9], image[:, :9])
        np.testing.assert_array_equal(out[:, -9:], image[:, -9:])
        self.assertTrue((out[:, 24:-24] != image[:, 24:-24]).any())
        image[:, 48:] = 128
        out, _ = gabor_enhance(image, self.mask)
        np.testing.assert_array_equal(out[:, 48:], image[:, 48:])

    def test_unmasked_flat_gaps_in_periodic_and_curved_ridges(self):
        y, x = np.mgrid[-48:48, -48:48]
        changed = []
        for seed in range(70000, 70100):
            rng = np.random.default_rng(seed)
            theta, phi = rng.uniform(0, np.pi, 2)
            distance = x * np.cos(theta) + y * np.sin(theta)
            if seed % 2:
                distance += 0.004 * y * y
            image = np.rint(128 + 60 * np.cos(2 * np.pi * distance / 9)).astype(np.uint8)
            width = 1 + seed % 16
            gap = (np.abs(x * np.cos(phi) + y * np.sin(phi)) <= width / 2) & (x*x + y*y < 900)
            image[gap] = (64, 200, 128, 100, 160)[seed % 5]
            with self.subTest(seed=seed, width=width):
                out, excluded = gabor_enhance(image, self.mask)
                self.assertFalse(excluded.any())
                np.testing.assert_array_equal(out[gap], image[gap])
                changed.append((out[~gap] != image[~gap]).mean())
                self.assertGreater(changed[-1], 0)
        self.assertGreater(np.mean(changed), 0.3)

    def test_flat_strip_parallel_to_ridges(self):
        image = np.rint(wave_pattern(0, size=96)).astype(np.uint8)
        for width in (1, 2, 4, 8, 16):
            damaged = image.copy()
            damaged[:, 46:46 + width] = 128
            out, _ = gabor_enhance(damaged, self.mask)
            np.testing.assert_array_equal(out[:, 46:46 + width], damaged[:, 46:46 + width])

    def test_pure_noise_is_not_enhanced(self):
        for seed in range(5):
            noise = np.random.default_rng(seed).integers(0, 256, (96, 96), dtype=np.uint8)
            for coherence in (0.5, 0.0):
                out, _ = gabor_enhance(noise, self.mask, coherence_threshold=coherence)
                self.assertLess(float((out != noise).mean()), 0.01)
            smooth = np.clip(np.rint(np.random.default_rng(seed).normal(128, 50, (96, 96))), 0, 255)
            smooth = cv2.GaussianBlur(smooth, (0, 0), 2).astype(np.uint8)
            out, _ = gabor_enhance(smooth, self.mask)
            self.assertLess(float((out != smooth).mean()), 0.01)

    def test_unreliable_orientation_is_skipped(self):
        noisy = noisy_pattern(30, 9.0, 25, 0)[1]
        out_low, _ = gabor_enhance(noisy, self.mask, coherence_threshold=0.0)
        out_high, _ = gabor_enhance(noisy, self.mask, coherence_threshold=0.99)
        self.assertGreater(float((out_low != noisy).mean()), 0.5)
        self.assertLess(float((out_high != noisy).mean()), 0.01)
        constant = np.full((40, 40), 90, np.uint8)
        out, _ = gabor_enhance(constant, np.zeros((40, 40), bool), coherence_threshold=0.0,
                               periodicity_threshold=0.0)
        np.testing.assert_array_equal(out, constant)

    def test_no_excessive_saturation(self):
        # Enforce the observed range even when the amplitude bound is wider.
        y, x = np.mgrid[:96, :96]
        rng = np.random.default_rng(6)
        for wavelength, kernel_size, sigma in ((9.0, 17, 4.0), (3.0, 7, 1.5), (11.0, 17, 4.0),
                                                (16.0, 33, 8.0)):
            footprint = np.ones((kernel_size, kernel_size), np.uint8)
            for amplitude, noise in ((127.5, 0.0), (30.0, 0.0), (60.0, 25.0)):
                image = 127.5 + amplitude * np.cos(2 * np.pi * (0.8 * x + 0.6 * y) / wavelength)
                image = np.clip(np.rint(image + rng.normal(0, noise, image.shape)), 0, 255)
                image = image.astype(np.uint8)
                out, _ = gabor_enhance(image, self.mask, kernel_size=kernel_size, sigma=sigma,
                                       wavelength=wavelength)
                self.assertGreater(float((out != image).mean()), 0.15)
                low = cv2.erode(image, footprint, borderType=cv2.BORDER_REPLICATE).astype(int)
                high = cv2.dilate(image, footprint, borderType=cv2.BORDER_REPLICATE).astype(int)
                self.assertTrue((out <= high).all())
                self.assertTrue((out >= low).all())
                self.assertFalse(((out == 0) & (image != 0)).any())
                self.assertFalse(((out == 255) & (image != 255)).any())

    def test_extreme_wavelengths_rejected(self):
        for kwargs in ({"wavelength": 2.0}, {"wavelength": 2.99}, {"wavelength": 11.4},
                       {"wavelength": 40.0}, {"wavelength": 100.0, "kernel_size": 301, "sigma": 4.0},
                       {"sigma": 0.5}, {"wavelength": 3.0, "kernel_size": 17, "sigma": 0.6}):
            with self.assertRaises(ValueError):
                gabor_enhance(self.image, self.mask, **kwargs)
        out, _ = gabor_enhance(self.image, self.mask, wavelength=11.3)  # just inside the span limit
        self.assertEqual(out.shape, self.image.shape)

    def test_exclusion_propagation_exact(self):
        mask = np.zeros((80, 80), bool)
        mask[40, 12] = True
        mask[0, 79] = True
        image = np.rint(wave_pattern(30, size=80)).astype(np.uint8)
        for kwargs in ({}, {"kernel_size": 9, "sigma": 2.0, "wavelength": 5.0, "orientation_window": 21},
                       {"kernel_size": 13, "sigma": 3.0, "wavelength": 6.0, "orientation_window": 31,
                        "periodicity_window": 7}):
            _, excluded = gabor_enhance(image, mask, **kwargs)
            np.testing.assert_array_equal(excluded, chebyshev_dilate(mask, footprint_radius(**{
                key: value for key, value in kwargs.items() if key != "sigma"})))
        self.assertEqual(footprint_radius(), 26)

    def test_excluded_and_nearby_pixels_keep_original_values(self):
        # A missing region is never filled: excluded pixels and every pixel
        # whose footprint reaches them keep their original values.
        image = np.rint(wave_pattern(30, size=128)).astype(np.uint8)
        mask = np.zeros(image.shape, bool)
        mask[55:70, 55:70] = True
        image[mask] = 0
        out, excluded = gabor_enhance(image, mask)
        np.testing.assert_array_equal(excluded, chebyshev_dilate(mask, 26))
        np.testing.assert_array_equal(out[excluded], image[excluded])
        self.assertTrue((out[mask] == 0).all())
        self.assertTrue((out[~excluded] != image[~excluded]).any())

    def test_excluded_values_never_influence_output(self):
        image = np.rint(wave_pattern(30, size=128)).astype(np.uint8)
        mask = np.zeros(image.shape, bool)
        mask[20, 30] = mask[100, 90] = mask[64, 5] = True
        first, excluded = gabor_enhance(image, mask)
        self.assertTrue((first[~excluded] != image[~excluded]).any())
        for fill in (0, 255):
            altered = image.copy()
            altered[mask] = fill
            second, excluded2 = gabor_enhance(altered, mask)
            np.testing.assert_array_equal(excluded2, excluded)
            np.testing.assert_array_equal(second[~excluded], first[~excluded])
            np.testing.assert_array_equal(second[excluded], altered[excluded])

    def test_background_preserved_and_not_excluded(self):
        image = np.rint(wave_pattern(30, size=128)).astype(np.uint8)
        foreground = np.zeros(image.shape, bool)
        foreground[8:120, 8:120] = True
        out, excluded = gabor_enhance(image, np.zeros(image.shape, bool), foreground)
        self.assertFalse(excluded.any())
        np.testing.assert_array_equal(out[~foreground], image[~foreground])
        near_background = chebyshev_dilate(~foreground, 26)
        np.testing.assert_array_equal(out[near_background], image[near_background])
        self.assertTrue((out[~near_background] != image[~near_background]).any())
        altered = image.copy()
        altered[~foreground] = 255
        out2, _ = gabor_enhance(altered, np.zeros(image.shape, bool), foreground)
        np.testing.assert_array_equal(out2[~near_background], out[~near_background])

    def test_boundaries_and_tiny_images(self):
        out, excluded = gabor_enhance(self.image, self.mask)
        self.assertFalse(excluded.any())  # no exclusions appear at the image border
        for shape in ((1, 1), (2, 3), (5, 40)):
            image = np.random.default_rng(3).integers(0, 256, shape, dtype=np.uint8)
            out, excluded = gabor_enhance(image, np.zeros(shape, bool))
            self.assertEqual((out.shape, out.dtype, excluded.shape), (shape, np.uint8, shape))
            np.testing.assert_array_equal(out, image)

    def test_fully_excluded(self):
        out, excluded = gabor_enhance(self.image, np.ones(self.image.shape, bool))
        np.testing.assert_array_equal(out, self.image)
        self.assertTrue(excluded.all())

    def test_immutability_and_views(self):
        image, mask = read_only(self.image), read_only(self.mask)
        foreground = read_only(np.ones(self.image.shape, bool))
        out, excluded = gabor_enhance(image, mask, foreground)
        np.testing.assert_array_equal(image, self.image)
        self.assertFalse(mask.any())
        self.assertTrue(foreground.all())
        for array in (out, excluded):
            self.assertTrue(array.flags.writeable)
            self.assertFalse(np.shares_memory(array, image) or np.shares_memory(array, mask))
        view = self.image[::-1, ::-1]
        np.testing.assert_array_equal(gabor_enhance(view, self.mask)[0],
                                      gabor_enhance(np.ascontiguousarray(view), self.mask)[0])

    def test_invalid_parameters(self):
        image, mask = self.image, self.mask
        with self.assertRaises(TypeError):
            gabor_enhance(image.astype(np.float32), mask)
        with self.assertRaises(TypeError):
            gabor_enhance(image, mask.astype(np.uint8))
        with self.assertRaises(ValueError):
            gabor_enhance(image, mask[:10])
        with self.assertRaises(TypeError):
            gabor_enhance(image, mask, foreground=np.ones(image.shape, np.uint8))
        with self.assertRaises(ValueError):
            gabor_enhance(image, mask, foreground=np.ones((3, 3), bool))
        for kwargs in ({"kernel_size": 16}, {"orientation_window": 1}, {"coherence_threshold": 1.5},
                       {"coherence_threshold": -0.1}, {"coherence_threshold": float("nan")},
                       {"num_orientations": 0}, {"sigma": -2.0}, {"wavelength": 0.5},
                       {"gamma": float("inf")}, {"sigma": 10**400}, {"periodicity_window": 4},
                       {"periodicity_threshold": 1.1}, {"periodicity_threshold": -10**400}):
            with self.assertRaises(ValueError):
                gabor_enhance(image, mask, **kwargs)
        for kwargs in ({"num_orientations": 8.0}, {"num_orientations": True},
                       {"orientation_window": "15"}, {"coherence_threshold": None},
                       {"periodicity_window": 19.0}, {"periodicity_threshold": "0.3"}):
            with self.assertRaises(TypeError):
                gabor_enhance(image, mask, **kwargs)
        with self.assertRaises(ValueError):
            estimate_orientation(image, mask, window_size=4)

    def test_band_matches_enhancement_and_ignores_excluded_values(self):
        noisy = noisy_pattern(30, 9.0, 20, 3)[1]
        mask = np.zeros(noisy.shape, bool)
        mask[40:46, 50:56] = True
        band, supported, enhanced, excluded = gabor_band(noisy, mask)
        expected, expected_mask = gabor_enhance(noisy, mask)
        np.testing.assert_array_equal(enhanced, expected)
        np.testing.assert_array_equal(excluded, expected_mask)
        self.assertTrue(supported.any())
        self.assertFalse((supported & excluded).any())
        self.assertTrue((band[~supported] == 0).all())
        altered = noisy.copy()
        altered[mask] = 255 - altered[mask]
        band2, supported2, _, _ = gabor_band(altered, mask)
        np.testing.assert_array_equal(supported2, supported)
        np.testing.assert_array_equal(band2, band)

    def test_contract_compatibility(self):
        damage = np.zeros(self.image.shape, bool)
        damage[20, 5:90] = True
        for damage_type in D:
            severity = S.NONE if damage_type == D.CLEAN else S.MODERATE
            request = RestorationRequest(self.image, damage_type, severity, damage, self.mask)
            out, excluded = gabor_enhance(request.image, request.exclusion_mask)
            result = RestorationResult(request, out, excluded)
            np.testing.assert_array_equal(result.restored, out)
            np.testing.assert_array_equal(result.exclusion_mask, excluded)
            if damage_type in (D.SCRATCH, D.PARTIAL_MISSING):
                self.assertTrue(excluded[:47, :].all())  # row 20 plus radius 26
                np.testing.assert_array_equal(out[excluded], self.image[excluded])


if __name__ == "__main__":
    unittest.main()
