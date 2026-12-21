"""Regressions for evidence-driven noise restoration (audit findings 1 and 5)."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.common.contracts import DamageType as D, RestorationRequest, Severity as S
from src.restoration import AdaptiveRestorer
from src.restoration import adaptive_restorer
from src.restoration import noise
from src.restoration.noise import _smooth, detect_impulses, estimate_noise_sigma, remove_impulses

LEVELS = (S.MILD, S.MODERATE, S.SEVERE)


def ridges(rng, size=128, sharp=False):
    """Oblique ridges, optionally near-binary (saturating) like inked prints."""
    y, x = np.mgrid[:size, :size]
    theta = rng.uniform(0, np.pi)
    wave = np.cos(2 * np.pi * (x * np.cos(theta) + y * np.sin(theta)) / rng.uniform(7, 11))
    if sharp:
        wave = np.tanh(2.5 * wave) / np.tanh(2.5)
    return np.clip(np.rint(128 + rng.uniform(60, 120) * wave), 0, 255).astype(np.uint8)


def salt_and_pepper(rng, image, density):
    noisy = image.copy()
    hit = rng.random(image.shape) < density
    noisy[hit] = rng.choice(np.array([0, 255], np.uint8), int(hit.sum()))
    return noisy, hit


def gaussian(rng, image, sigma):
    return np.clip(np.rint(image + rng.normal(0, sigma, image.shape)), 0, 255).astype(np.uint8)


def mae(a, b):
    return float(np.abs(a.astype(float) - b).mean())


class NoiseRestorationTests(unittest.TestCase):
    def setUp(self):
        self.restorer = AdaptiveRestorer()

    def restore(self, image, level, damage=None, mask=None):
        mask = np.zeros(image.shape, bool) if mask is None else mask
        return self.restorer.restore(RestorationRequest(image, D.NOISE, level, damage, mask))

    def test_sparse_impulses_on_saturated_ridges(self):
        # Audit seed 52869: near-binary ridges with sparse 0/255 impulses
        # were smoothed into MAE 1.05 -> 19.63. Only impulses may change.
        for case in range(24):
            rng = np.random.default_rng(52_869 + case)
            clean = ridges(rng, sharp=True)
            noisy, hit = salt_and_pepper(rng, clean, (0.01, 0.03, 0.05)[case % 3])
            with self.subTest(case=case):
                out = self.restore(noisy, LEVELS[case % 3]).restored
                self.assertLessEqual(mae(out, clean), mae(noisy, clean))
                # A ridge tip cut by the image border can look exactly like
                # an impulse; allow a handful of such pixels, nothing more.
                self.assertLessEqual(int(((out != noisy) & ~hit).sum()), 3)

    def test_impulse_noise_improves_at_every_severity(self):
        # Mild and moderate impulse noise used to get Gaussian smoothing,
        # which spread every impulse: 100% of such cases got worse. An
        # impulse touching a dark ridge pixel on a steep slope can look like
        # a ridge ending and is kept on purpose, so removal is not total.
        before = after = 0.0
        removed = []
        for case in range(36):
            rng = np.random.default_rng(7_000 + case)
            clean = ridges(rng, sharp=case % 2 == 1)
            density = (0.02, 0.05, 0.1)[case % 3]
            noisy, hit = salt_and_pepper(rng, clean, density)
            with self.subTest(case=case, density=density):
                out = self.restore(noisy, LEVELS[case % 3]).restored
                self.assertLess(mae(out, clean), 0.8 * mae(noisy, clean))
            before += mae(noisy, clean)
            after += mae(out, clean)
            visible = hit & (np.abs(noisy.astype(int) - clean) > 60)
            removed.append((out[visible] != noisy[visible]).mean())
        self.assertLess(after, 0.4 * before)
        self.assertGreater(np.mean(removed), 0.6)

    def test_light_gaussian_noise_is_never_made_worse(self):
        # Smoothing light noise on sharp ridges removes more ridge than
        # noise; the risk estimate must then keep the image as it is.
        worse = 0
        for case in range(30):
            rng = np.random.default_rng(8_000 + case)
            clean = ridges(rng, sharp=True)
            noisy = gaussian(rng, clean, (3, 6, 9)[case % 3])
            out = self.restore(noisy, LEVELS[case % 3]).restored
            worse += mae(out, clean) > mae(noisy, clean) + 0.05
        self.assertLessEqual(worse, 1)

    def test_heavy_gaussian_noise_is_reduced(self):
        for case in range(12):
            rng = np.random.default_rng(8_500 + case)
            clean = ridges(rng)
            noisy = gaussian(rng, clean, 25)
            with self.subTest(case=case):
                out = self.restore(noisy, S.SEVERE).restored
                self.assertLess(mae(out, clean), 0.85 * mae(noisy, clean))

    def test_no_new_saturation(self):
        # Audit finding 5: the severe median created new 0 and 255 pixels
        # (98 of 3000 cases), all on impulse or clipped noise.
        for case in range(30):
            rng = np.random.default_rng(9_000 + case)
            clean = ridges(rng, sharp=True)
            noisy, _ = salt_and_pepper(rng, gaussian(rng, clean, 20), 0.12)
            with self.subTest(case=case):
                out = self.restore(noisy, LEVELS[case % 3]).restored
                self.assertFalse(((out == 0) & (noisy != 0)).any())
                self.assertFalse(((out == 255) & (noisy != 255)).any())

    def test_ridge_endings_and_graded_lines_are_not_impulses(self):
        # A thin dark line fading into a bright valley (60, 103, 152) was
        # once flagged as impulses; such structure must never be flagged.
        image = np.full((64, 64), 225, np.uint8)
        for step, value in enumerate((60, 103, 152)):
            image[20 + step, 30 - step] = value
        image[50:52, 50:52] = 0  # a 2x2 dark dot
        for twins in (1, 2):
            impulses, _ = detect_impulses(image, np.ones(image.shape, bool), max_twins=twins)
            self.assertFalse(impulses.any())

    def test_thin_lines_and_dots_survive_dense_impulse_removal(self):
        # Severe impulse noise accepts clusters of three equal values; a
        # constant line of five or more pixels stays protected upstream.
        rng = np.random.default_rng(14)
        noisy, _ = salt_and_pepper(rng, ridges(rng), 0.1)
        structure = np.zeros(noisy.shape, bool)
        structure[40, 10:30] = True        # one-pixel line
        structure[90:92, 90:92] = True     # 2x2 dot
        noisy[structure] = 20
        out = self.restore(noisy, S.SEVERE).restored
        np.testing.assert_array_equal(out[structure], noisy[structure])

    def test_clean_ridges_are_returned_unchanged(self):
        for sharp in (False, True):
            image = ridges(np.random.default_rng(10), sharp=sharp)
            for level in LEVELS:
                with self.subTest(sharp=sharp, level=level):
                    np.testing.assert_array_equal(self.restore(image, level).restored, image)

    def test_insufficient_evidence_changes_nothing(self):
        rng = np.random.default_rng(11)
        noisy, _ = salt_and_pepper(rng, ridges(rng), 0.1)
        damage = np.zeros(noisy.shape, bool)
        damage[60:66, 60:66] = True  # 36 pixels: too few to judge
        result = self.restore(noisy, S.SEVERE, damage)
        np.testing.assert_array_equal(result.restored, noisy)
        self.assertIsNone(estimate_noise_sigma(noisy, damage))

    def test_each_executed_pass_propagates_exclusions(self):
        # Impulses plus Gaussian noise run two 3x3 passes: radius 2. Pure
        # impulse noise runs one: radius 1. Excluded values never leak.
        y, x = np.mgrid[:128, :128]
        for case, (sigma, radius) in enumerate(((20, 2), (0, 1))):
            rng = np.random.default_rng(12 + case)
            clean = ridges(rng)
            noisy, _ = salt_and_pepper(rng, gaussian(rng, clean, sigma), 0.05)
            distance = np.maximum(abs(y - 64), abs(x - 64))
            mask = distance <= 1
            first = self.restore(noisy, S.SEVERE, mask=mask)
            expected = distance <= 1 + radius
            with self.subTest(sigma=sigma):
                np.testing.assert_array_equal(first.exclusion_mask, expected)
                altered = noisy.copy()
                altered[mask] = 255 - altered[mask]
                second = self.restore(altered, S.SEVERE, mask=mask)
                np.testing.assert_array_equal(second.exclusion_mask, expected)
                np.testing.assert_array_equal(second.restored[~expected], first.restored[~expected])

    def test_excluded_values_cannot_change_impulse_statistics_or_output(self):
        y, x = np.mgrid[:64, :64]
        mask = (x % 8 == 0) & (y % 8 == 0)
        rng = np.random.default_rng(0)
        wave = 128 + 80 * np.cos(2 * np.pi * (0.8*x + 0.6*y) / 9)
        image = np.clip(wave + rng.normal(0, 6, x.shape), 0, 255).astype(np.uint8)
        image[rng.random(x.shape) < 0.08] = 0
        original = noise.replacement_error
        errors = []

        def record(*args):
            errors.append(original(*args))
            return errors[-1]

        with patch.object(noise, "replacement_error", record):
            first, second = [self.restore(np.where(mask, v, image), S.SEVERE, mask=mask)
                             for v in (0, 255)]
        self.assertEqual(len(errors), 2)
        self.assertIsNotNone(errors[0])
        self.assertEqual(errors[0], errors[1])
        np.testing.assert_array_equal(first.exclusion_mask, second.exclusion_mask)
        np.testing.assert_array_equal(first.restored[~mask], second.restored[~mask])

    def test_localized_impulse_control_uses_verified_flags(self):
        rng = np.random.default_rng(29)
        image, _ = salt_and_pepper(rng, ridges(rng), 0.08)
        y, x = np.indices(image.shape)
        mask = (x % 13 == 0) & (y % 13 == 0)
        damage = x < 64
        safe = ~cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        # Force the transition band, where both control checks run.
        with patch.object(noise, "_ridge_period", return_value=5.5), \
                patch.object(noise, "impulse_benefit", wraps=noise.impulse_benefit) as benefit, \
                patch.object(noise, "replacement_error", wraps=noise.replacement_error) as error:
            a, b = [self.restore(np.where(mask, v, image), S.SEVERE, damage, mask)
                    for v in (0, 255)]
        self.assertEqual(benefit.call_count, 2)
        self.assertEqual(error.call_count, 2)
        for call in benefit.call_args_list:
            np.testing.assert_array_equal(call.args[3], safe)
        for call in error.call_args_list:
            np.testing.assert_array_equal(call.args[2], safe)
        np.testing.assert_array_equal(a.exclusion_mask, b.exclusion_mask)
        np.testing.assert_array_equal(a.restored[~mask], b.restored[~mask])

    def test_large_images(self):
        # Regression: the along-ridge noise estimate used cv2.remap with a
        # 1 x N map, which OpenCV rejects once N reaches 32767 pixels.
        rng = np.random.default_rng(15)
        clean = ridges(rng, size=300)
        noisy = gaussian(rng, clean, 20)
        out = self.restore(noisy, S.SEVERE).restored
        self.assertLess(mae(out, clean), mae(noisy, clean))

    def test_writes_stay_inside_the_damage_mask(self):
        rng = np.random.default_rng(13)
        clean = ridges(rng)
        noisy, _ = salt_and_pepper(rng, gaussian(rng, clean, 20), 0.05)
        damage = np.zeros(noisy.shape, bool)
        damage[:, 40:100] = True
        out = self.restore(noisy, S.SEVERE, damage).restored
        np.testing.assert_array_equal(out[~damage], noisy[~damage])
        self.assertLess(mae(out[damage], clean[damage]), mae(noisy[damage], clean[damage]))



    def test_fine_ridge_noise(self):
        from src.restoration.noise import _ridge_period

        y, x = np.mgrid[:128, :128]
        damage = (x >= 32) & (x < 96)
        excluded = (y < 5)
        for period in (2.7, 3.2, 3.8):
            wave = np.cos(2 * np.pi * (0.8*x + 0.6*y) / period)
            clean = np.clip(128 + 150 * wave, 0, 255).astype(np.uint8)
            self.assertAlmostEqual(_ridge_period(clean, ~excluded), period, delta=0.4)
            for level, sigma in zip(LEVELS, (7, 15, 26)):
                with self.subTest(period=period, level=level):
                    noisy = gaussian(np.random.default_rng(42), clean, sigma)
                    image = np.where(damage, noisy, clean)
                    result = self.restore(image, level, damage, excluded)
                    out = result.restored
                    fixed = ~damage | excluded
                    np.testing.assert_array_equal(out[fixed], image[fixed])
                    np.testing.assert_array_equal(result.exclusion_mask, excluded)
                    self.assertLess(np.mean((out.astype(float)-clean)**2),
                                    np.mean((image.astype(float)-clean)**2))
                    self.assertGreater(out[damage].std(), 0.95 * clean[damage].std())
                    if level == S.MILD:
                        full = self.restore(image, S.MODERATE, damage, excluded).restored
                        self.assertTrue(np.any(full != image))
                        np.testing.assert_array_equal(out, np.rint((image.astype(float) + full) / 2))
                    np.testing.assert_array_equal(self.restore(image, level).restored, image)
            np.testing.assert_array_equal(self.restore(clean, S.SEVERE, damage).restored, clean)


class Phase8AAuditTests(unittest.TestCase):
    """Deterministic regressions for the Phase 8A audit findings."""

    def test_gaussian_divergence_matches_replicated_border(self):
        # SURE needs d f_i / d y_i. BORDER_REPLICATE feeds edge pixels into
        # their own outer taps, so edges and corners weigh more than the
        # interior; compare against finite differences of the same filter.
        rng = np.random.default_rng(21)
        for shape in ((6, 7), (1, 5), (2, 2)):
            image = rng.integers(40, 200, shape).astype(np.uint8)
            for sigma in (0.55, 0.8):
                kernel = cv2.getGaussianKernel(3, sigma)
                blur = lambda v: cv2.sepFilter2D(v, cv2.CV_64F, kernel, kernel,
                                                 borderType=cv2.BORDER_REPLICATE)
                base = blur(image.astype(np.float64))
                expected = np.zeros(shape)
                for index in np.ndindex(shape):
                    moved = image.astype(np.float64)
                    moved[index] += 1.0
                    expected[index] = (blur(moved) - base)[index]
                _, _, divergence = _smooth(f"g{sigma}", image, np.zeros(shape, bool))
                with self.subTest(shape=shape, sigma=sigma):
                    np.testing.assert_allclose(divergence, expected, atol=1e-9)

    def test_median_divergence_splits_ties_and_border_copies(self):
        # Hand-derived: an interior median with two tied samples moves with
        # the centre half the time; a corner of a constant 2x2 image owns 4
        # of its 9 samples, a block among 4 tied units (sizes 4, 2, 2, 1).
        image = np.array([[10, 50, 90], [20, 50, 80], [30, 70, 60]], np.uint8)
        _, _, divergence = _smooth("median", image, np.zeros(image.shape, bool))
        self.assertAlmostEqual(divergence[1, 1], 0.5)
        flat = np.full((2, 2), 7, np.uint8)
        _, _, divergence = _smooth("median", flat, np.zeros(flat.shape, bool))
        # The size-4 block covers rank 5 when 1-4 samples precede it: with
        # one or two of the other blocks before it (places 2 and 3 of 4,
        # every subset qualifies), never first or last: 1/2.
        np.testing.assert_allclose(divergence, 0.5)
        # Without ties the centre either is the median or is not.
        distinct = np.arange(9, dtype=np.uint8).reshape(3, 3) * 20
        _, _, divergence = _smooth("median", distinct, np.zeros((3, 3), bool))
        self.assertEqual(divergence[1, 1], 1.0)

    def test_opposite_impulses_never_vote_in_a_replacement(self):
        # Salt beside pepper: the pepper must not pull the salt's median.
        image = np.full((5, 5), 100, np.uint8)
        image[1:4, 1:4] = [[90, 92, 94], [96, 255, 0], [98, 99, 97]]
        impulses = np.zeros(image.shape, bool)
        impulses[2, 2] = impulses[2, 3] = True
        joined = np.zeros((8,) + image.shape, bool)
        out = remove_impulses(image, impulses, joined, np.ones(image.shape, bool),
                              np.ones(image.shape, bool))
        self.assertEqual(out[2, 2], np.median([90, 92, 94, 96, 98, 99, 97]))
        self.assertNotIn(out[2, 3], (0, 255))

    def test_impulses_without_verified_support_are_kept(self):
        # Fewer than three verified non-impulse neighbours: no value is guessed.
        image = np.full((5, 5), 120, np.uint8)
        image[2, 2] = 255
        impulses = np.zeros(image.shape, bool)
        impulses[1:4, 1:4] = True
        impulses[1, 1] = impulses[1, 2] = False
        joined = np.zeros((8,) + image.shape, bool)
        everything = np.ones(image.shape, bool)
        out = remove_impulses(image, impulses, joined, everything, everything)
        self.assertEqual(out[2, 2], 255)
        impulses[:] = False
        impulses[2, 2] = True
        verified = np.zeros(image.shape, bool)
        verified[1, 1] = verified[3, 3] = True
        out = remove_impulses(image, impulses, joined, everything, verified)
        self.assertEqual(out[2, 2], 255)
        verified[1, 2] = True
        out = remove_impulses(image, impulses, joined, everything, verified)
        self.assertEqual(out[2, 2], 120)

    def test_impulse_beside_a_gap_of_its_level_is_removed(self):
        # A 0 impulse two pixels beside a 0 gap chained the gap's cluster
        # and was protected with it; the gap itself must stay protected.
        rng = np.random.default_rng(8)
        image = ridges(rng, size=48)
        image[20, 10:30] = 0
        for dx in (12, 18, 24):
            image[22, dx] = 0
        runs = adaptive_restorer._flat_runs(image, np.zeros(image.shape, bool))
        self.assertTrue(runs[20, 10:30].all())
        self.assertFalse(runs[22, [12, 18, 24]].any())

    def test_dotted_gaps_stay_protected(self):
        # A gap thinner than a pixel rasterizes into dots two pixels apart.
        image = ridges(np.random.default_rng(9), size=48)
        image[24, 4:44:2] = 17
        runs = adaptive_restorer._flat_runs(image, np.zeros(image.shape, bool))
        self.assertTrue(runs[24, 4:44:2].all())

    def test_flat_runs_ignore_memory_layout(self):
        # Fortran-order masks dropped every protected run: the result was
        # written through ravel(), which copies non-C-contiguous arrays.
        rng = np.random.default_rng(10)
        base = ridges(rng, size=96)
        base[30, 10:70] = 0
        base[60, 8:80:2] = 255
        base[10:40, 50] = 17
        excluded = np.zeros(base.shape, bool)
        excluded[70:90, 20:60] = True
        excluded[30, 40:45] = True
        layouts = {
            "c": lambda a: np.ascontiguousarray(a),
            "fortran": lambda a: np.asfortranarray(a),
            "reversed": lambda a: np.ascontiguousarray(a[::-1, ::-1])[::-1, ::-1],
            "strided": lambda a: np.repeat(np.repeat(a, 2, 0), 3, 1)[::2, ::3],
            "transposed": lambda a: np.ascontiguousarray(a.T).T,
        }
        expected = adaptive_restorer._flat_runs(base.copy(), excluded.copy())
        self.assertTrue(expected[30, 10:40].all())
        self.assertTrue(expected[60, 8:80:2].all())
        for image_layout, image_view in layouts.items():
            for mask_layout, mask_view in layouts.items():
                image, mask = image_view(base), mask_view(excluded)
                np.testing.assert_array_equal(image, base)
                np.testing.assert_array_equal(mask, excluded)
                with self.subTest(image=image_layout, mask=mask_layout):
                    runs = adaptive_restorer._flat_runs(image, mask)
                    self.assertEqual(runs.dtype, np.bool_)
                    np.testing.assert_array_equal(runs, expected)


if __name__ == "__main__":
    unittest.main()
