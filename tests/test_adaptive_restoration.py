import unittest

import cv2
import numpy as np

from src.common.contracts import (
    DamageType as D, RestorationRequest, RestorationResult, Restorer, Severity as S,
)
from src.preprocessing import to_grayscale
from src.restoration import AdaptiveRestorer
from src.restoration.filters import gaussian_filter


LEVELS = (S.MILD, S.MODERATE, S.SEVERE)
ACTIVE = (D.NOISE, D.BLUR, D.LOW_CONTRAST)


class AdaptiveRestorationTests(unittest.TestCase):
    def setUp(self):
        self.restorer: Restorer = AdaptiveRestorer()
        self.y, self.x = np.mgrid[:128, :128]
        self.empty = np.zeros(self.x.shape, bool)
        self.wave = np.cos(2 * np.pi * (0.8 * self.x + 0.6 * self.y) / 9)
        self.clean = 128 + 50 * self.wave
        noise = np.random.default_rng(71).normal(0, 16, self.x.shape)
        self.noisy = np.clip(np.rint(self.clean + noise), 0, 255).astype(np.uint8)
        self.faint = np.rint(128 + 10 * self.wave).astype(np.uint8)

    def request(self, kind, level, damage=None, mask=None, image=None):
        if image is None:
            image = self.faint if kind == D.LOW_CONTRAST else self.noisy
        return RestorationRequest(image, kind, level, damage,
                                  self.empty if mask is None else mask)

    def test_all_sixteen_combinations(self):
        damage = (self.x >= 20) & (self.x < 110)
        mixed = (self.y == 63) & (self.x < 40)
        for kind in D:
            for level in ((S.NONE,) if kind == D.CLEAN else LEVELS):
                with self.subTest(kind=kind, level=level):
                    req = self.request(kind, level, damage, mixed)
                    result = self.restorer.restore(req)
                    self.assertIsInstance(result, RestorationResult)
                    self.assertIs(result.request, req)
                    self.assertTrue(result.exclusion_mask[req.exclusion_mask].all())
                    keep = ~damage | result.exclusion_mask
                    np.testing.assert_array_equal(result.restored[keep], req.image[keep])
                    np.testing.assert_array_equal(result.matching_mask(), ~result.exclusion_mask)
                    if kind in ACTIVE:
                        self.assertTrue((result.restored != req.image).any())
                    else:
                        expected = mixed if kind == D.CLEAN else mixed | damage
                        np.testing.assert_array_equal(result.exclusion_mask, expected)
                        np.testing.assert_array_equal(result.restored, req.image)

    def test_unknown_and_empty_irrecoverable_damage_blocks_matching(self):
        for kind in (D.SCRATCH, D.PARTIAL_MISSING):
            for damage in (None, self.empty):
                result = self.restorer.restore(self.request(kind, S.SEVERE, damage))
                self.assertTrue(result.exclusion_mask.all())
                np.testing.assert_array_equal(result.restored, self.noisy)
                with self.assertRaises(ValueError):
                    result.matching_mask()

    def test_empty_target_and_fully_excluded(self):
        for kind in ACTIVE:
            req = self.request(kind, S.MODERATE, self.empty)
            result = self.restorer.restore(req)
            np.testing.assert_array_equal(result.restored, req.image)
            self.assertTrue(result.matching_mask().all())
            blocked = self.request(kind, S.SEVERE, mask=~self.empty)
            result = self.restorer.restore(blocked)
            np.testing.assert_array_equal(result.restored, blocked.image)
            with self.assertRaises(ValueError):
                result.matching_mask()

    def test_unknown_recoverable_location_and_severity(self):
        for kind in ACTIVE:
            changes = []
            for level in LEVELS:
                req = self.request(kind, level)
                out = self.restorer.restore(req).restored
                changes.append(np.abs(out.astype(float) - req.image).mean())
                if kind == D.LOW_CONTRAST:
                    self.assertGreater(out.std(), self.faint.std())
                else:
                    self.assertLess(np.abs(out - self.clean).mean(),
                                    np.abs(self.noisy - self.clean).mean())
            if kind != D.NOISE:
                # Noise filtering follows the measured noise, not only the
                # label: one image may get the same filter at two levels.
                self.assertEqual(len(set(changes)), 3)
                self.assertTrue(np.all(np.diff(changes) > 0))

    def test_noise_selection_follows_the_evidence(self):
        # Gaussian noise of sigma 16: smoothing is chosen at every level and
        # never more than the severity allows (mild: Gaussian 0.55 only).
        for level in LEVELS:
            out = self.restorer.restore(self.request(D.NOISE, level)).restored
            self.assertLess(np.abs(out - self.clean).mean(),
                            0.8 * np.abs(self.noisy - self.clean).mean())
        expected, _ = gaussian_filter(self.noisy, self.empty, 3, 0.55)
        np.testing.assert_array_equal(
            self.restorer.restore(self.request(D.NOISE, S.MILD)).restored, expected)

    def test_local_propagation_and_excluded_intensity_invariance(self):
        damage = self.x >= 60
        for kind, radius in ((D.NOISE, 1), (D.BLUR, 26), (D.LOW_CONTRAST, 0)):
            distance = np.maximum(abs(self.y - 64), abs(self.x - 64))
            mask = (distance == 0) | ((self.x == 0) & (self.y == 0))
            req = self.request(kind, S.SEVERE, damage, mask)
            first = self.restorer.restore(req)
            expected = mask | (damage & (distance <= radius))
            np.testing.assert_array_equal(first.exclusion_mask, expected)
            altered = req.image.copy()
            altered[mask] = 255 - altered[mask]
            second = self.restorer.restore(self.request(kind, S.SEVERE, damage, mask, altered))
            np.testing.assert_array_equal(second.exclusion_mask, expected)
            np.testing.assert_array_equal(second.restored[~expected], first.restored[~expected])
            np.testing.assert_array_equal(second.restored[expected], altered[expected])

    def test_contrast_does_not_split_flat_ridge_extrema(self):
        for period in (9, 11):
            image = np.rint(128 + 8 * np.cos(2 * np.pi * self.x / period)).astype(np.uint8)
            req = self.request(D.LOW_CONTRAST, S.SEVERE, image=image)
            out = self.restorer.restore(req).restored
            order = np.argsort(image.ravel())
            self.assertTrue((np.diff(out.ravel()[order].astype(int)) >= 0).all())
            self.assertGreater(out.std(), image.std())

    def test_flat_gap_and_background(self):
        gap = (self.x >= 58) & (self.x < 68)
        background = self.y < 17
        for kind in ACTIVE:
            image = self.request(kind, S.SEVERE).image.copy()
            image[gap] = 128
            image[background] = 210
            result = self.restorer.restore(self.request(kind, S.SEVERE, image=image))
            keep = gap | background
            if kind == D.LOW_CONTRAST:
                # One monotone tone curve: plateaus stay uniform, order is kept.
                for region in (gap & ~background, background):
                    self.assertEqual(len(np.unique(result.restored[region])), 1)
                order = np.argsort(image.ravel(), kind="stable")
                self.assertTrue((np.diff(result.restored.ravel()[order].astype(int)) >= 0).all())
            else:
                np.testing.assert_array_equal(result.restored[keep], image[keep])
            self.assertTrue(result.matching_mask().all())

    def assert_marks_only_written_footprint(self, result, original, footprint):
        """README rule 3 on the write area: new marks stay inside the footprint,
        and every pixel inside it that was not marked keeps its value."""
        added = result.exclusion_mask & ~original
        self.assertFalse((added & ~footprint).any())
        self.assertTrue(result.exclusion_mask[original].all())
        kept = footprint & ~result.exclusion_mask
        np.testing.assert_array_equal(result.restored[kept], result.request.image[kept])

    def test_no_evidence_no_change_but_executed_filters_propagate(self):
        mask = (self.x == 63) & (self.y == 32)
        distance = np.maximum(abs(self.y - 32), abs(self.x - 63))
        # A constant image has no foreground, so no filter runs.
        for kind in ACTIVE:
            req = self.request(kind, S.SEVERE, mask=mask, image=np.full_like(self.noisy, 120))
            result = self.restorer.restore(req)
            np.testing.assert_array_equal(result.restored, req.image)
            np.testing.assert_array_equal(result.exclusion_mask, mask)
        # Gabor runs but finds no ridge evidence: values stay, footprint is marked.
        for pattern in (self.x > 45, abs(self.x - 5) < 2):
            image = np.where(pattern, 200, 35).astype(np.uint8)
            result = self.restorer.restore(self.request(D.BLUR, S.SEVERE, mask=mask, image=image))
            np.testing.assert_array_equal(result.restored, image)
            self.assert_marks_only_written_footprint(result, mask, distance <= 26)
        blocked = (self.x % 32 == 0) & (self.y % 32 == 0)
        req = self.request(D.BLUR, S.SEVERE, mask=blocked)
        result = self.restorer.restore(req)
        np.testing.assert_array_equal(result.restored, req.image)
        points = np.arange(0, 128, 32)
        near = ((np.abs(self.x[..., None] - points).min(-1) <= 26)
                & (np.abs(self.y[..., None] - points).min(-1) <= 26))
        self.assert_marks_only_written_footprint(result, blocked, near)

    def test_pipeline_determinism_and_immutability(self):
        gray = to_grayscale(np.repeat(self.noisy[:, :, None], 3, axis=2))
        previous, mask = gaussian_filter(gray, (self.x == 12) & (self.y == 12))
        req = self.request(D.BLUR, S.MODERATE, ~self.empty, mask, previous)
        first = self.restorer.restore(req)
        second = self.restorer.restore(req)
        np.testing.assert_array_equal(first.restored, second.restored)
        np.testing.assert_array_equal(first.exclusion_mask, second.exclusion_mask)
        np.testing.assert_array_equal(req.image, previous)
        np.testing.assert_array_equal(req.exclusion_mask, mask)
        self.assertTrue(req.damage_mask.all())
        self.assertTrue(first.exclusion_mask[mask].all())
        self.assertTrue((first.exclusion_mask & ~mask).any())
        self.assertTrue((first.restored != previous).any())
        for array in (req.image, req.damage_mask, req.exclusion_mask,
                      first.restored, first.exclusion_mask):
            self.assertFalse(array.flags.writeable)
        first.matching_mask()[:] = False
        self.assertTrue(first.matching_mask().any())

    def test_invalid_request_and_tiny_input(self):
        with self.assertRaises(TypeError):
            self.restorer.restore(None)
        for kind in ACTIVE:
            image = np.array([[0, 255]], np.uint8)
            req = self.request(kind, S.MILD, mask=image < 0, image=image)
            np.testing.assert_array_equal(self.restorer.restore(req).restored, image)


def ridge_reference(rng, size=96):
    """Straight, square-ish or curved ridges, periods 7-11, with clean values."""
    y, x = np.mgrid[:size, :size].astype(float)
    period = rng.uniform(7, 11)
    style = rng.integers(3)
    if style == 2:
        cx, cy = rng.uniform(-60, 150, 2)
        distance = np.hypot(x - cx, y - cy)
    else:
        angle = rng.uniform(0, np.pi)
        distance = x * np.cos(angle) + y * np.sin(angle)
    wave = np.cos(2 * np.pi * distance / period + rng.uniform(0, 2 * np.pi))
    if style == 1:
        wave = np.tanh(2.5 * wave) / np.tanh(2.5)
    return rng.uniform(110, 145) + rng.uniform(40, 100) * wave


def short_gap(rng, kind, length, width, size=96):
    """A 5-7 pixel constant gap traced along a line or an arc."""
    cy, cx = rng.uniform(30, 66, 2)
    t = np.linspace(-0.5, 0.5, 4 * length) * (length - 1)
    if kind == "curved":
        radius = rng.uniform(3, 6)
        angles = rng.uniform(0, 2 * np.pi) + t / radius
        points = np.stack([cy + radius * np.sin(angles), cx + radius * np.cos(angles)], 1)
    else:
        angle = {"horizontal": 0.0, "vertical": np.pi / 2,
                 "diagonal": rng.choice([np.pi / 4, 3 * np.pi / 4]) + rng.uniform(-0.3, 0.3)}[kind]
        points = np.stack([cy + t * np.sin(angle), cx + t * np.cos(angle)], 1)
    gap = np.zeros((size, size), bool)
    for py, px in np.rint(points).astype(int):
        gap[py:py + width, px:px + width] = True
    return gap


def expand_gap(gap):
    """The gap and the 3x3 filter outputs that read it."""
    return cv2.dilate(gap.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0


class AuditRegressionTests(unittest.TestCase):
    """Deterministic regressions for the Phase 7 audit findings."""

    def setUp(self):
        self.restorer = AdaptiveRestorer()
        self.y, self.x = np.mgrid[:96, :96].astype(float)

    def test_noise_never_fills_constant_gaps(self):
        # Thin, diagonal and wide constant gaps inside noisy ridges must keep
        # their value: filtering would draw ridges into them from both sides.
        for case in range(150):
            rng = np.random.default_rng(2000 + case)
            clean = ridge_reference(rng)
            noisy = clean + rng.normal(0, (8, 15, 25)[case % 3], clean.shape)
            phi = rng.uniform(0, np.pi)
            width = (0.9, 1, 1.5, 2, 3, 6)[case % 6]
            across = (self.x - 48) * np.cos(phi) + (self.y - 48) * np.sin(phi)
            along = -(self.x - 48) * np.sin(phi) + (self.y - 48) * np.cos(phi)
            gap = (np.abs(across) <= width / 2) & (np.abs(along) < rng.uniform(10, 40))
            image = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
            image[gap] = rng.integers(60, 200)
            req = RestorationRequest(image, D.NOISE, LEVELS[case % 3], None,
                                     np.zeros(image.shape, bool))
            with self.subTest(case=case):
                out = self.restorer.restore(req).restored
                np.testing.assert_array_equal(out[gap], image[gap])
                # Light noise may be left alone when smoothing would cost
                # more ridge detail than it removes; it must never worsen.
                self.assertLessEqual(np.abs(out[~gap] - clean[~gap]).mean(),
                                     np.abs(image[~gap] - clean[~gap]).mean())

    def test_noise_keeps_short_gaps_in_every_orientation(self):
        # Regression: 5-7 pixel diagonal gaps were filled with ridges (93 of
        # these 240 cases). Denoising elsewhere must never raise the error and
        # must reduce it overall; light noise may be left alone when the
        # risk estimate predicts too small a gain.
        before = after = 0.0
        for case in range(240):
            rng = np.random.default_rng(50_000 + case)
            kind = ("horizontal", "vertical", "diagonal", "curved")[case % 4]
            theta = rng.uniform(0, np.pi)
            clean = 128 + rng.uniform(40, 80) * np.cos(
                2 * np.pi * (self.x * np.cos(theta) + self.y * np.sin(theta)) / rng.uniform(7, 11))
            noisy = clean + rng.normal(0, (8, 15, 25)[case % 3], clean.shape)
            image = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
            gap = short_gap(rng, kind, int(rng.integers(5, 8)), int(rng.integers(1, 3)))
            image[gap] = rng.integers(60, 200)
            req = RestorationRequest(image, D.NOISE, LEVELS[case % 3], None,
                                     np.zeros(image.shape, bool))
            with self.subTest(case=case, kind=kind):
                out = self.restorer.restore(req).restored
                np.testing.assert_array_equal(out[gap], image[gap])
                self.assertLessEqual(np.abs(out[~gap] - clean[~gap]).mean(),
                                     np.abs(image[~gap] - clean[~gap]).mean())
            before += np.abs(image[~gap] - clean[~gap]).mean()
            after += np.abs(out[~gap] - clean[~gap]).mean()
        self.assertLess(after, 0.8 * before)

    def saturated_case(self, rng, value, kind, length, width):
        """High-amplitude noisy ridges (noise clips at 0/255) and a gap."""
        theta = rng.uniform(0, np.pi)
        clean = np.clip(128 + rng.uniform(80, 140) * np.cos(
            2 * np.pi * (self.x * np.cos(theta) + self.y * np.sin(theta)) / rng.uniform(7, 11)),
            0, 255)
        gap = short_gap(rng, kind, length, width)
        while gap.sum() < 5:
            gap = short_gap(rng, kind, length, width)
        return clean, gap

    def test_noise_keeps_short_gaps_at_every_intensity(self):
        # Regression: 0 and 255 gaps of 5-7 pixels were filled (about 85% of
        # cases) because saturated levels needed four times the run length.
        # Protecting the gap must not cost denoising elsewhere: the error
        # must match restoring the same noisy image without the gap.
        values = (0, 1, 127, 128, 254, 255)
        kinds = ("horizontal", "vertical", "diagonal", "curved")
        before = after = 0.0
        for case in range(432):
            rng = np.random.default_rng(90_000 + case)
            value, kind = values[case % 6], kinds[(case // 6) % 4]
            length, level = 5 + (case // 24) % 3, (case // 72) % 3
            clean, gap = self.saturated_case(rng, value, kind, length, 1 + case % 2)
            noisy = clean + rng.normal(0, (8, 15, 25)[level], clean.shape)
            plain = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
            image = plain.copy()
            image[gap] = value
            empty = np.zeros(image.shape, bool)
            with self.subTest(case=case, value=value, kind=kind, length=length):
                out = self.restorer.restore(
                    RestorationRequest(image, D.NOISE, LEVELS[level], None, empty)).restored
                np.testing.assert_array_equal(out[gap], image[gap])
                reference = self.restorer.restore(
                    RestorationRequest(plain, D.NOISE, LEVELS[level], None, empty)).restored
                far = ~expand_gap(gap)
                error = np.abs(out[far] - clean[far]).mean()
                self.assertLessEqual(error, np.abs(reference[far] - clean[far]).mean() + 0.05)
                before += np.abs(image[far] - clean[far]).mean()
                after += error
        self.assertLess(after, 0.8 * before)

    def test_salt_and_pepper_removed_while_saturated_gaps_kept(self):
        # Isolated 0/255 impulses must still be removed, nearly as well as
        # without the gap; a saturated gap of the same values must be kept.
        kinds = ("horizontal", "vertical", "diagonal", "curved")
        errors = {density: np.zeros(3) for density in (0.02, 0.05, 0.1, 0.15)}
        removed = {density: [] for density in errors}
        for case in range(120):
            rng = np.random.default_rng(95_000 + case)
            value, kind = (0, 255)[case % 2], kinds[(case // 2) % 4]
            density = (0.02, 0.05, 0.1, 0.15)[case % 4]
            theta = rng.uniform(0, np.pi)
            clean = np.rint(128 + rng.uniform(40, 80) * np.cos(
                2 * np.pi * (self.x * np.cos(theta) + self.y * np.sin(theta)) / rng.uniform(7, 11)))
            gap = short_gap(rng, kind, 5 + case % 3, 1 + (case // 8) % 2)
            while gap.sum() < 5:
                gap = short_gap(rng, kind, 5 + case % 3, 1 + (case // 8) % 2)
            plain = clean.astype(np.uint8)
            impulses = rng.random(clean.shape) < density
            plain[impulses] = rng.choice(np.array([0, 255], np.uint8), int(impulses.sum()))
            image = plain.copy()
            image[gap] = value
            empty = np.zeros(image.shape, bool)
            with self.subTest(case=case, value=value, kind=kind):
                out = self.restorer.restore(
                    RestorationRequest(image, D.NOISE, S.SEVERE, None, empty)).restored
                np.testing.assert_array_equal(out[gap], image[gap])
            reference = self.restorer.restore(
                RestorationRequest(plain, D.NOISE, S.SEVERE, None, empty)).restored
            far = ~expand_gap(gap)
            errors[density] += [np.abs(image[far] - clean[far]).mean(),
                                np.abs(out[far] - clean[far]).mean(),
                                np.abs(reference[far] - clean[far]).mean()]
            hit = impulses & far
            removed[density].append((out[hit] != image[hit]).mean())
        for density, (before, after, without_gap) in errors.items():
            with self.subTest(density=density):
                self.assertLessEqual(after, 1.03 * without_gap)
                limit = {0.02: 0.8, 0.05: 0.5, 0.1: 0.5, 0.15: 0.85}[density]
                self.assertLess(after, limit * before)
                if density <= 0.1:
                    self.assertGreater(np.mean(removed[density]), 0.95)

    def test_blur_restoration_never_worsens(self):
        # Without ridge evidence (very strong blur) the image is returned
        # unchanged; every change must reduce the error to the reference.
        improved = 0
        for case in range(250):
            rng = np.random.default_rng(3000 + case)
            clean = ridge_reference(rng)
            sigma = (1.0, 1.6, 2.2)[case % 3] * rng.uniform(0.8, 1.2)
            blurred = cv2.GaussianBlur(clean, (0, 0), sigma) + rng.normal(0, 1, clean.shape)
            image = np.clip(np.rint(blurred), 0, 255).astype(np.uint8)
            req = RestorationRequest(image, D.BLUR, LEVELS[case % 3], None,
                                     np.zeros(image.shape, bool))
            with self.subTest(case=case, sigma=sigma):
                out = self.restorer.restore(req).restored.astype(float)
                if (out == image).all():
                    continue
                self.assertLess(np.abs(out - clean).mean(), np.abs(image - clean).mean())
                improved += 1
        self.assertGreaterEqual(improved, 200)

    def test_contrast_correction_adds_no_saturation(self):
        stretched = 0
        for case in range(150):
            rng = np.random.default_rng(4000 + case)
            clean = ridge_reference(rng)
            scale = (0.5, 0.3, 0.15, 0.08, 0.04)[case % 5]
            faint = clean.mean() + scale * (clean - clean.mean())
            image = np.clip(np.rint(faint + rng.normal(0, 1, faint.shape)), 0, 255).astype(np.uint8)
            req = RestorationRequest(image, D.LOW_CONTRAST, LEVELS[case % 3], None,
                                     np.zeros(image.shape, bool))
            with self.subTest(case=case):
                out = self.restorer.restore(req).restored
                self.assertFalse(((out == 0) | (out == 255)).any())
                if scale >= 0.15:
                    self.assertGreater(out.std(), image.std())
                stretched += out.std() > image.std()
        self.assertGreaterEqual(stretched, 120)
        y, x = np.mgrid[:128, :128]
        faint = np.rint(128 + 10 * np.cos(2 * np.pi * (0.8 * x + 0.6 * y) / 9)).astype(np.uint8)
        out = self.restorer.restore(RestorationRequest(
            faint, D.LOW_CONTRAST, S.SEVERE, None, np.zeros(faint.shape, bool))).restored
        self.assertEqual(int(((out == 0) | (out == 255)).sum()), 0)
        self.assertGreater(out.std(), 3 * faint.std())

    def test_footprint_propagation_is_unconditional(self):
        # Regression: exclusions far from any changed pixel used to be left
        # unpropagated. Every executed filter must mark its footprint
        # (median 3x3: radius 1, Gabor: radius 26) on the pixels it writes,
        # keep the original exclusions and their original values.
        rng = np.random.default_rng(5)
        y, x = np.mgrid[:96, :192]
        ridges = cv2.GaussianBlur(128 + 60 * np.cos(2 * np.pi * x / 9), (0, 0), 1.6)
        texture = cv2.GaussianBlur(rng.normal(128, 60, x.shape), (0, 0), 1.2)
        image = np.clip(np.rint(np.where(x < 60, ridges, texture)), 0, 255).astype(np.uint8)
        noisy = np.clip(np.rint(np.where(x < 60, ridges, 128) + rng.normal(0, 20, x.shape)),
                        0, 255).astype(np.uint8)
        for cy, cx in ((48, 170), (48, 30), (2, 100), (90, 189)):
            mask = (abs(y - cy) <= 2) & (abs(x - cx) <= 2)
            distance = np.maximum(abs(y - cy), abs(x - cx))
            for kind, picture, radius in ((D.BLUR, image, 26), (D.NOISE, noisy, 1)):
                for damage in (None, x >= 100):
                    req = RestorationRequest(picture, kind, S.SEVERE, damage, mask)
                    result = self.restorer.restore(req)
                    expected = distance <= radius + 2
                    if damage is not None:
                        expected &= damage
                    with self.subTest(kind=kind, centre=(cy, cx), damage=damage is not None):
                        if kind == D.NOISE:
                            np.testing.assert_array_equal(result.exclusion_mask, mask | expected)
                        else:  # Gabor marks only the pixels it writes.
                            AdaptiveRestorationTests.assert_marks_only_written_footprint(
                                self, result, mask, mask | expected)
                        np.testing.assert_array_equal(result.restored[mask], picture[mask])
                        if damage is not None:
                            outside = ~damage & ~mask
                            np.testing.assert_array_equal(result.restored[outside],
                                                          picture[outside])
