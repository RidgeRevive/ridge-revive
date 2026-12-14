"""Regressions for blur and low-contrast restoration (audit findings 2 and 3)."""
import unittest

import cv2
import numpy as np

from src.common.contracts import DamageType as D, RestorationRequest, Severity as S
from src.restoration import AdaptiveRestorer

LEVELS = (S.MILD, S.MODERATE, S.SEVERE)


def ridges(rng, binary, amplitude=(70, 100), size=128):
    """Oblique ridges; ``binary`` makes them near-binary like inked prints."""
    y, x = np.mgrid[:size, :size]
    theta = rng.uniform(0, np.pi)
    wave = np.cos(2 * np.pi * (x * np.cos(theta) + y * np.sin(theta)) / rng.uniform(7, 11))
    if binary:
        wave = np.tanh(2.5 * wave) / np.tanh(2.5)
    return np.clip(np.rint(rng.uniform(115, 140) + rng.uniform(*amplitude) * wave),
                   0, 255).astype(np.uint8)


def mae(a, b):
    return float(np.abs(a.astype(float) - b).mean())


class BlurAndContrastTests(unittest.TestCase):
    def setUp(self):
        self.restorer = AdaptiveRestorer()
        self.empty = np.zeros((128, 128), bool)

    def restore(self, image, kind, level, damage=None):
        return self.restorer.restore(
            RestorationRequest(image, kind, level, damage, self.empty)).restored

    def test_sharp_prints_labelled_blur_are_not_oversharpened(self):
        # Audit finding 2: a sharp print labelled blur was amplified to
        # MAE 9.5 on average (worst 31.8 here). The gain is capped by the
        # larger of the print's ink-paper half range and the weakest normal
        # ridge amplitude (75), so a full-contrast print gains nothing and
        # no changed pixel gets further from the mid level than that.
        errors = []
        for case in range(30):
            image = ridges(np.random.default_rng(case), binary=case % 2 == 0)
            ink, paper = np.percentile(image, (0.5, 99.5))
            reach = max((paper - ink) / 2, 75)
            low = min(image.min(), (ink + paper) / 2 - reach - 0.5)
            high = max(image.max(), (ink + paper) / 2 + reach + 0.5)
            for level in LEVELS:
                with self.subTest(case=case, level=level):
                    out = self.restore(image, D.BLUR, level)
                    changed = out != image
                    self.assertTrue((out[changed] >= low).all())
                    self.assertTrue((out[changed] <= high).all())
                    errors.append(mae(out, image))
        self.assertLess(max(errors), 8.0)
        self.assertLess(np.mean(errors), 2.5)

    def test_overstated_blur_severity_never_worsens(self):
        # Mild blur labelled severe made 25 of these 30 prints worse.
        for case in range(30):
            rng = np.random.default_rng(100 + case)
            clean = ridges(rng, binary=case % 2 == 0)
            image = np.clip(np.rint(cv2.GaussianBlur(clean.astype(float), (0, 0), 1.0)),
                            0, 255).astype(np.uint8)
            with self.subTest(case=case):
                out = self.restore(image, D.BLUR, S.SEVERE)
                self.assertLessEqual(mae(out, clean), mae(image, clean))

    def test_genuine_blur_is_still_enhanced(self):
        # A blurred print beside a sharp one: the sharp part shows the ink
        # levels, so the blurred ridges are amplified toward them.
        improved = 0
        for case in range(20):
            rng = np.random.default_rng(150 + case)
            clean = ridges(rng, binary=case % 2 == 0)
            blurred = cv2.GaussianBlur(clean.astype(float), (0, 0), 1.6)
            damage = np.zeros(clean.shape, bool)
            damage[:, 40:] = True
            image = np.clip(np.rint(np.where(damage, blurred, clean)), 0, 255).astype(np.uint8)
            out = self.restore(image, D.BLUR, S.MODERATE, damage)
            with self.subTest(case=case):
                self.assertLessEqual(mae(out[damage], clean[damage]),
                                     mae(image[damage], clean[damage]))
            improved += mae(out[damage], clean[damage]) < mae(image[damage], clean[damage]) - 0.5
        self.assertGreaterEqual(improved, 15)

    def test_global_blur_is_restored_toward_the_clean_print(self):
        # Phase 8B audit: capping the gain at the blurred print's own range
        # left global blur almost untouched (MAE 30.9 -> 29.4 for sigma 1.6;
        # HEAD 21.6). Absolute errors against the clean references, also
        # when the severity overstates the blur by one level.
        for level, sigma, base, bound in ((S.MODERATE, 1.6, 600, 24.0),
                                          (S.SEVERE, 2.2, 650, 38.0),
                                          (S.SEVERE, 1.6, 700, 24.0)):
            before, after = [], []
            for case in range(20):
                clean = ridges(np.random.default_rng(base + case), binary=case % 2 == 0)
                image = np.clip(np.rint(cv2.GaussianBlur(clean.astype(float), (0, 0), sigma)),
                                0, 255).astype(np.uint8)
                out = self.restore(image, D.BLUR, level)
                before.append(mae(image, clean))
                after.append(mae(out, clean))
                with self.subTest(sigma=sigma, level=level, case=case):
                    self.assertLessEqual(after[-1], before[-1])
            with self.subTest(sigma=sigma, level=level):
                self.assertLess(np.mean(after), bound)
                self.assertLess(np.mean(after), 0.85 * np.mean(before))

    def test_contrast_ignores_verified_outliers(self):
        # Audit finding 3: two verified outliers pinned the min-max stretch
        # (spread ratio 0.12). Robust percentiles ignore them.
        for case in range(20):
            clean = ridges(np.random.default_rng(200 + case), binary=case % 2 == 0).astype(float)
            faint = np.rint(clean.mean() + 0.2 * (clean - clean.mean())).astype(np.uint8)
            spoiled = faint.copy()
            spots = ([40, 80, 60], [40, 90, 20])
            spoiled[spots] = (0, 255, 3)
            keep = np.ones(faint.shape, bool)
            keep[spots] = False
            with self.subTest(case=case):
                reference = self.restore(faint, D.LOW_CONTRAST, S.SEVERE)
                out = self.restore(spoiled, D.LOW_CONTRAST, S.SEVERE)
                self.assertGreater(out[keep].std(), 0.95 * reference[keep].std())
                self.assertGreater(out[keep].std(), 1.1 * faint[keep].std())
                self.assertFalse(((out == 0) & (spoiled != 0)).any())
                self.assertFalse(((out == 255) & (spoiled != 255)).any())

    def test_normal_contrast_is_left_alone(self):
        # A full-contrast print labelled low contrast was stretched further
        # (MAE up to 23.5 here). Correction fades out as contrast nears normal.
        for case in range(30):
            image = ridges(np.random.default_rng(300 + case), binary=case % 2 == 0,
                           amplitude=(90, 110))
            with self.subTest(case=case):
                np.testing.assert_array_equal(
                    self.restore(image, D.LOW_CONTRAST, LEVELS[case % 3]), image)

    def test_stretch_adapts_to_existing_contrast(self):
        # Fainter prints are stretched more, and never past the 16-239 band.
        rng = np.random.default_rng(400)
        clean = ridges(rng, binary=False).astype(float)
        gains = []
        for factor in (0.15, 0.3, 0.5, 0.65):
            faint = np.rint(clean.mean() + factor * (clean - clean.mean())).astype(np.uint8)
            out = self.restore(faint, D.LOW_CONTRAST, S.SEVERE)
            gains.append(out.std() / faint.std())
            spread = np.percentile(out, 99) - np.percentile(out, 1)
            self.assertLessEqual(spread, 255 - 2 * 16 + 1)
        self.assertTrue(np.all(np.diff(gains) < 0), gains)
        self.assertGreaterEqual(min(gains), 1.0)

    def test_one_tone_curve_without_seams(self):
        # Audit finding 3: only coherent ridge areas were stretched, so a
        # gray level kept its value beside a stretched copy of itself,
        # drawing a tonal edge. Equal inputs must map to equal outputs.
        rng = np.random.default_rng(500)
        clean = ridges(rng, binary=False).astype(float)
        texture = cv2.GaussianBlur(rng.normal(128, 150, clean.shape), (0, 0), 1.5)
        mixed = np.where(np.arange(128)[None, :] < 64, clean, texture)
        faint = np.clip(np.rint(mixed.mean() + 0.2 * (mixed - mixed.mean())), 0, 255).astype(np.uint8)
        out = self.restore(faint, D.LOW_CONTRAST, S.SEVERE)
        # Ridges (coherent) and texture (incoherent) are both stretched;
        # the texture half went only 5.5 -> 8.4 with 31 split gray levels.
        self.assertGreater(out[:, :64].std(), 3 * faint[:, :64].std())
        self.assertGreater(out[:, 64:].std(), 2 * faint[:, 64:].std())
        # Protected flat patches keep their level, and so does every pixel
        # of that level: one monotone curve over the whole print.
        for level in np.unique(faint):
            values = out[faint == level]
            self.assertEqual(values.min(), values.max(), level)
        order = np.argsort(faint.ravel(), kind="stable")
        self.assertTrue((np.diff(out.ravel()[order].astype(int)) >= 0).all())


if __name__ == "__main__":
    unittest.main()
