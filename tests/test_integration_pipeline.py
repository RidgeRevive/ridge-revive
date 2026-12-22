"""Person 1 pipeline regressions using synthetic engineering images only."""
from dataclasses import replace
import inspect
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.integration import (
    Availability,
    ClassificationSource,
    HeatmapOptions,
    IntegrationError,
    IntegrationPipeline,
    create_request,
)
from src.quality.metrics import CLARITY_RADIUS, coherence_map, footprint_mask
from src.quality.score import QualityReport, combine, compare
from src.visualization.heatmap import block_scores, overlay


class PipelineTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:64, :80]
        self.image = ((3 * x + 5 * y + 60 * ((x // 8 + y // 8) % 2)) % 256).astype(np.uint8)
        self.excluded = np.zeros(self.image.shape, bool)
        self.pipeline = IntegrationPipeline()

    def request(self, *, image=None, damage_type=DamageType.CLEAN, severity=Severity.NONE,
                damage_mask=None, exclusion_mask=None):
        return create_request(
            self.image if image is None else image,
            damage_type,
            severity,
            damage_mask=damage_mask,
            exclusion_mask=self.excluded if exclusion_mask is None else exclusion_mask,
        )

    def pipeline_returning(self, restored):
        restorer = SimpleNamespace(restore=Mock(return_value=restored))
        return IntegrationPipeline(restorer=restorer), restorer

    def heatmap_arrays(self, metric="clarity"):
        heatmaps = self.pipeline.run(
            self.request(), heatmaps=HeatmapOptions(metric=metric),
        ).heatmaps
        return heatmaps.before_scores, heatmaps.before_coverage

    def assert_failure(self, stage, action, cause=None):
        with self.assertRaises(IntegrationError) as raised:
            action()
        error = raised.exception
        self.assertEqual(error.stage, stage)
        self.assertEqual(error.status.state, Availability.FAILED)
        self.assertTrue(error.status.message)
        if cause is not None:
            self.assertIs(error.__cause__, cause)
        return error

    def assert_unverified(self, result):
        self.assertEqual(result.eligibility_status.state, Availability.UNAVAILABLE)
        self.assertIsNone(result.eligibility_mask)
        self.assertEqual(result.coverage, 0.0)
        self.assertIsNone(result.analysis_mask)
        self.assertEqual(result.analysis_coverage, 0.0)
        self.assertEqual(result.quality_status.state, Availability.UNAVAILABLE)
        self.assertIsNone(result.quality)
        self.assertEqual(result.matching_status.state, Availability.UNAVAILABLE)
        self.assertTrue(result.warnings)

    def test_builder_uses_shared_contract_and_snapshots_inputs(self):
        damage = self.excluded.copy()
        damage[12:20, 15:30] = True
        excluded = self.excluded.copy()
        excluded[2:5, 3:8] = True
        request = self.request(damage_type=DamageType.NOISE, severity=Severity.MILD,
                               damage_mask=damage, exclusion_mask=excluded)
        self.assertIsInstance(request, RestorationRequest)
        expected_image = self.image.copy()
        expected_damage = damage.copy()
        expected_excluded = excluded.copy()
        self.image[:] = 0
        damage[:] = False
        excluded[:] = False
        np.testing.assert_array_equal(request.image, expected_image)
        np.testing.assert_array_equal(request.damage_mask, expected_damage)
        np.testing.assert_array_equal(request.exclusion_mask, expected_excluded)

    def test_exclusion_mask_is_mandatory(self):
        with self.assertRaises(TypeError):
            create_request(self.image, DamageType.CLEAN, Severity.NONE)
        with self.assertRaises(TypeError):
            create_request(self.image, DamageType.CLEAN, Severity.NONE, exclusion_mask=None)

    def test_builder_rejects_invalid_images(self):
        for image in (self.image.astype(float), np.empty((0, 80), np.uint8),
                      self.image[..., None], self.image.tolist()):
            with self.subTest(image_type=type(image).__name__, shape=getattr(image, "shape", None)):
                with self.assertRaises((TypeError, ValueError)):
                    self.request(image=image)

    def test_builder_rejects_invalid_exclusion_masks(self):
        for excluded in (self.excluded.astype(np.uint8), self.excluded[:10],
                         self.excluded[..., None], self.excluded.tolist()):
            with self.subTest(mask_type=type(excluded).__name__):
                with self.assertRaises((TypeError, ValueError)):
                    self.request(exclusion_mask=excluded)

    def test_builder_rejects_invalid_damage_masks(self):
        for damage in (self.excluded.astype(np.uint8), self.excluded[:10],
                       self.excluded[..., None], self.excluded.tolist()):
            with self.subTest(mask_type=type(damage).__name__):
                with self.assertRaises((TypeError, ValueError)):
                    self.request(damage_mask=damage)

    def test_builder_rejects_invalid_labels_and_severity(self):
        for damage_type, severity in (("clean", Severity.NONE),
                                     (DamageType.NOISE, "mild"),
                                     (DamageType.CLEAN, Severity.SEVERE),
                                     (DamageType.NOISE, Severity.NONE)):
            with self.subTest(damage_type=damage_type, severity=severity):
                with self.assertRaises((TypeError, ValueError)):
                    self.request(damage_type=damage_type, severity=severity)

    def test_pipeline_rejects_non_contract_requests_before_restoration(self):
        restorer = SimpleNamespace(restore=Mock())
        pipeline = IntegrationPipeline(restorer=restorer)
        for request in (None, self.image,
                        SimpleNamespace(image=self.image, exclusion_mask=self.excluded)):
            with self.subTest(request_type=type(request).__name__):
                with self.assertRaises(TypeError):
                    pipeline.run(request)
        restorer.restore.assert_not_called()

    def test_clean_image_is_preserved_and_quality_is_real(self):
        request = self.request()
        result = self.pipeline.run(request)
        self.assertIs(result.restoration.request, request)
        np.testing.assert_array_equal(result.restoration.restored, request.image)
        np.testing.assert_array_equal(result.eligibility_mask, np.ones(self.image.shape, bool))
        self.assertEqual(result.coverage, 1.0)
        self.assertEqual(result.quality_status.state, Availability.AVAILABLE)
        self.assertTrue(result.quality.before.scored and result.quality.after.scored)
        self.assertAlmostEqual(result.quality.score_delta, 0.0)
        self.assertIsNone(result.quality.psnr_before)
        self.assertIsNone(result.quality.ssim_after)

    def test_original_restoration_result_is_returned_without_replacement(self):
        request = self.request()
        restored = RestorationResult(request, request.image, request.exclusion_mask)
        pipeline, restorer = self.pipeline_returning(restored)
        result = pipeline.run(request)
        self.assertIs(result.restoration, restored)
        restorer.restore.assert_called_once_with(request)

    def test_clean_request_cannot_receive_changed_image_from_a_dependency(self):
        request = self.request()
        changed = request.image.copy()
        changed[30, 40] = 255 - changed[30, 40]
        restored = RestorationResult(request, changed, request.exclusion_mask)
        pipeline, _ = self.pipeline_returning(restored)
        self.assert_failure("restoration", lambda: pipeline.run(request))

    def test_dependency_cannot_write_outside_localized_damage_mask(self):
        damage = self.excluded.copy()
        damage[20:40, 25:55] = True
        request = self.request(damage_type=DamageType.NOISE, severity=Severity.MILD,
                               damage_mask=damage)
        changed = request.image.copy()
        changed[4, 6] = 255 - changed[4, 6]
        restored = RestorationResult(request, changed, request.exclusion_mask)
        pipeline, _ = self.pipeline_returning(restored)
        self.assert_failure("restoration", lambda: pipeline.run(request))

    def test_restoration_request_identity_mismatch_is_rejected(self):
        request = self.request()
        other_request = self.request()
        restored = RestorationResult(other_request, other_request.image, other_request.exclusion_mask)
        pipeline, _ = self.pipeline_returning(restored)
        with patch("src.quality.score.compare") as comparison:
            self.assert_failure("restoration", lambda: pipeline.run(request))
        comparison.assert_not_called()

    def test_invalid_restoration_result_type_is_rejected(self):
        request = self.request()
        pipeline, _ = self.pipeline_returning(SimpleNamespace(request=request, restored=request.image))
        self.assert_failure("restoration", lambda: pipeline.run(request))

    def test_restoration_cannot_drop_previous_exclusions(self):
        excluded = self.excluded.copy()
        excluded[12:20, 15:30] = True
        request = self.request(exclusion_mask=excluded)
        restored = RestorationResult(request, request.image, excluded)
        # Simulate a broken dependency bypassing the frozen shared contract.
        dropped = np.frombuffer(self.excluded.tobytes(), dtype=np.bool_).reshape(self.image.shape)
        object.__setattr__(restored, "exclusion_mask", dropped)
        pipeline, _ = self.pipeline_returning(restored)
        with patch("src.quality.score.compare") as comparison:
            error = self.assert_failure("restoration", lambda: pipeline.run(request))
        self.assertIn("discarded previously excluded", str(error.__cause__))
        comparison.assert_not_called()

    def test_restoration_cannot_change_excluded_pixel_values(self):
        excluded = self.excluded.copy()
        excluded[12:20, 15:30] = True
        request = self.request(exclusion_mask=excluded)
        restored = RestorationResult(request, request.image, excluded)
        damaged = request.image.copy()
        damaged[excluded] = 255 - damaged[excluded]
        changed = np.frombuffer(damaged.tobytes(), dtype=np.uint8).reshape(self.image.shape)
        object.__setattr__(restored, "restored", changed)
        pipeline, _ = self.pipeline_returning(restored)
        error = self.assert_failure("restoration", lambda: pipeline.run(request))
        self.assertIn("changed excluded image pixels", str(error.__cause__))

    def test_dependency_cannot_return_writable_restoration_arrays(self):
        request = self.request()
        for field in ("restored", "exclusion_mask"):
            with self.subTest(field=field):
                restored = RestorationResult(request, request.image, request.exclusion_mask)
                object.__setattr__(restored, field, getattr(restored, field).copy())
                pipeline, _ = self.pipeline_returning(restored)
                with patch("src.quality.score.compare") as comparison:
                    self.assert_failure("restoration", lambda: pipeline.run(request))
                comparison.assert_not_called()

    def test_unknown_scratch_and_partial_missing_localization_skip_analysis(self):
        for damage_type in (DamageType.SCRATCH, DamageType.PARTIAL_MISSING):
            for damage in (None, self.excluded):
                with self.subTest(damage_type=damage_type, localization=damage is not None):
                    request = self.request(damage_type=damage_type, severity=Severity.SEVERE,
                                           damage_mask=damage)
                    with patch("src.quality.score.compare") as comparison, \
                            patch("src.visualization.heatmap.block_scores") as scores, \
                            patch("src.visualization.heatmap.overlay") as rendering:
                        result = self.pipeline.run(request, heatmaps=HeatmapOptions())
                    self.assert_unverified(result)
                    self.assertEqual(result.heatmap_status.state, Availability.UNAVAILABLE)
                    self.assertIsNone(result.heatmaps)
                    self.assertTrue(result.restoration.exclusion_mask.all())
                    np.testing.assert_array_equal(result.restoration.restored, request.image)
                    comparison.assert_not_called()
                    scores.assert_not_called()
                    rendering.assert_not_called()

    def test_completely_excluded_image_skips_quality(self):
        request = self.request(exclusion_mask=np.ones(self.image.shape, bool))
        with patch("src.quality.score.compare") as comparison:
            result = self.pipeline.run(request)
        self.assert_unverified(result)
        comparison.assert_not_called()

    def test_known_missing_region_and_prior_exclusions_remain_unusable(self):
        missing = self.excluded.copy()
        missing[20:35, 30:45] = True
        prior = self.excluded.copy()
        prior[4:8, 6:13] = True
        request = self.request(damage_type=DamageType.PARTIAL_MISSING,
                               severity=Severity.MODERATE, damage_mask=missing,
                               exclusion_mask=prior)
        result = self.pipeline.run(request)
        combined = missing | prior
        np.testing.assert_array_equal(result.restoration.exclusion_mask, combined)
        self.assertFalse(result.eligibility_mask[combined].any())
        np.testing.assert_array_equal(result.restoration.restored[combined], request.image[combined])
        self.assertAlmostEqual(result.coverage, (~combined).mean())
        self.assertEqual(result.quality_status.state, Availability.AVAILABLE)

    def test_localized_noise_preserves_pixels_outside_damage_and_exclusions(self):
        image = np.random.default_rng(1203).integers(40, 215, self.image.shape, dtype=np.uint8)
        damage = self.excluded.copy()
        damage[12:50, 20:65] = True
        excluded = self.excluded.copy()
        excluded[28:31, 38:42] = True
        request = self.request(image=image, damage_type=DamageType.NOISE, severity=Severity.SEVERE,
                               damage_mask=damage, exclusion_mask=excluded)
        result = self.pipeline.run(request)
        preserve = ~damage | result.restoration.exclusion_mask
        np.testing.assert_array_equal(result.restoration.restored[preserve], request.image[preserve])
        self.assertTrue(result.restoration.exclusion_mask[excluded].all())
        self.assertFalse(result.eligibility_mask[excluded].any())
        self.assertEqual(result.restoration.restored.shape, image.shape)

    def test_real_low_contrast_restoration_changes_only_verified_pixels(self):
        y, x = np.mgrid[:64, :80]
        image = (116 + (x + 2 * y) % 25).astype(np.uint8)
        excluded = self.excluded.copy()
        excluded[25:35, 30:45] = True
        request = self.request(
            image=image, damage_type=DamageType.LOW_CONTRAST,
            severity=Severity.SEVERE, exclusion_mask=excluded,
        )
        result = self.pipeline.run(request)
        self.assertTrue((result.restoration.restored[~excluded] != request.image[~excluded]).any())
        np.testing.assert_array_equal(result.restoration.restored[excluded], request.image[excluded])
        self.assertEqual(result.restoration.restored.shape, request.image.shape)
        self.assertEqual(result.quality, compare(request.image, result.restoration.restored, result.analysis_mask))

    def test_quality_uses_final_exclusions_for_both_images(self):
        prior = self.excluded.copy()
        prior[2:8, 3:12] = True
        added = self.excluded.copy()
        added[25:35, 30:45] = True
        request = self.request(damage_type=DamageType.NOISE, severity=Severity.MILD,
                               exclusion_mask=prior)
        restored = RestorationResult(request, (request.image // 2).astype(np.uint8), added)
        pipeline, _ = self.pipeline_returning(restored)
        with patch("src.quality.score.compare", wraps=compare) as comparison:
            result = pipeline.run(request)
        comparison.assert_called_once()
        bound = inspect.signature(compare).bind(*comparison.call_args.args, **comparison.call_args.kwargs)
        self.assertIs(bound.arguments["before"], request.image)
        self.assertIs(bound.arguments["after"], restored.restored)
        np.testing.assert_array_equal(result.eligibility_mask, ~(prior | added))
        self.assertIs(bound.arguments["eligible"], result.analysis_mask)
        self.assertFalse(result.analysis_mask[prior | added].any())
        self.assertAlmostEqual(result.quality.before.coverage, result.analysis_coverage)
        self.assertAlmostEqual(result.quality.after.coverage, result.analysis_coverage)

    def test_excluded_intensities_do_not_change_quality_comparisons(self):
        excluded = self.excluded.copy()
        excluded[:, 40:] = True
        altered = self.image.copy()
        altered[excluded] = 255 - altered[excluded]
        first = self.pipeline.run(self.request(exclusion_mask=excluded))
        second = self.pipeline.run(self.request(image=altered, exclusion_mask=excluded))
        self.assertEqual(first.quality, second.quality)
        self.assertEqual(first.coverage, second.coverage)

    def test_tiny_verified_image_has_unavailable_scores_without_zero_substitution(self):
        image = np.array([[10, 30, 20], [40, 70, 60], [80, 90, 50]], np.uint8)
        result = self.pipeline.run(self.request(image=image, exclusion_mask=np.zeros(image.shape, bool)))
        self.assertEqual(result.eligibility_status.state, Availability.AVAILABLE)
        self.assertEqual(result.coverage, 1.0)
        self.assertEqual(result.quality_status.state, Availability.UNAVAILABLE)
        self.assertIsNotNone(result.quality)
        self.assertIsNone(result.quality.before.score)
        self.assertIsNone(result.quality.after.score)
        self.assertIsNone(result.quality.score_delta)
        self.assertTrue(result.warnings)

    def test_sparse_eligibility_is_not_treated_as_a_scored_area(self):
        excluded = np.ones(self.image.shape, bool)
        excluded[32, 40] = False
        result = self.pipeline.run(self.request(exclusion_mask=excluded))
        self.assertEqual(result.eligibility_status.state, Availability.AVAILABLE)
        self.assertAlmostEqual(result.coverage, 1 / self.image.size)
        self.assertEqual(result.quality_status.state, Availability.UNAVAILABLE)
        self.assertIsNone(result.quality.before.score)
        self.assertIsNone(result.quality.after.score)

    def test_genuine_zero_score_is_available_and_not_treated_as_missing(self):
        zero = combine(sharpness=0.0, contrast=0.0, noise_sigma=100.0, ridge_clarity=0.0)
        self.assertEqual(zero, 0.0)
        valid = self.pipeline.run(self.request()).quality
        report = replace(valid.before, sharpness=0.0, contrast=0.0,
                         noise_sigma=100.0, ridge_clarity=0.0, score=zero)
        comparison = replace(valid, before=report, after=report)
        with patch("src.quality.score.compare", return_value=comparison):
            result = self.pipeline.run(self.request())
        self.assertIs(result.quality, comparison)
        self.assertEqual(result.quality_status.state, Availability.AVAILABLE)
        self.assertEqual(result.quality.before.score, 0.0)
        self.assertEqual(result.quality.after.score, 0.0)
        self.assertEqual(result.quality.score_delta, 0.0)

    def test_eligibility_snapshot_is_immutable(self):
        result = self.pipeline.run(self.request())
        self.assertFalse(result.eligibility_mask.flags.writeable)
        with self.assertRaises(ValueError):
            result.eligibility_mask[0, 0] = False
        with self.assertRaises(ValueError):
            result.eligibility_mask.setflags(write=True)

    def test_analysis_mask_distinguishes_sampling_safety_from_matching_eligibility(self):
        excluded = self.excluded.copy()
        excluded[25:35, 30:45] = True
        result = self.pipeline.run(self.request(exclusion_mask=excluded))
        np.testing.assert_array_equal(result.eligibility_mask, ~excluded)
        self.assertAlmostEqual(result.coverage, (~excluded).mean())
        self.assertEqual(result.analysis_mask.shape, self.image.shape)
        self.assertEqual(result.analysis_mask.dtype, np.bool_)
        self.assertFalse(result.analysis_mask[23:37, 28:47].any())
        self.assertFalse(result.analysis_mask[:2].any())
        self.assertFalse(result.analysis_mask[-2:].any())
        self.assertFalse(result.analysis_mask[:, :2].any())
        self.assertFalse(result.analysis_mask[:, -2:].any())
        self.assertTrue(result.analysis_mask[10, 10])
        self.assertAlmostEqual(result.analysis_coverage, result.analysis_mask.mean())
        self.assertLess(result.analysis_coverage, result.coverage)
        self.assertEqual(result.quality.before.coverage, result.analysis_coverage)
        self.assertEqual(result.quality.after.coverage, result.analysis_coverage)

    def test_analysis_mask_snapshot_is_immutable(self):
        result = self.pipeline.run(self.request())
        self.assertFalse(result.analysis_mask.flags.writeable)
        with self.assertRaises(ValueError):
            result.analysis_mask[10, 10] = False
        with self.assertRaises(ValueError):
            result.analysis_mask.setflags(write=True)

    def test_tiny_verified_image_retains_raw_eligibility_when_analysis_is_unavailable(self):
        image = np.arange(9, dtype=np.uint8).reshape(3, 3)
        request = self.request(image=image, exclusion_mask=np.zeros(image.shape, bool))
        result = self.pipeline.run(request, heatmaps=HeatmapOptions(block_size=4))
        self.assertTrue(result.eligibility_mask.all())
        self.assertEqual(result.coverage, 1.0)
        self.assertIsNotNone(result.analysis_mask)
        self.assertFalse(result.analysis_mask.any())
        self.assertEqual(result.analysis_coverage, 0.0)
        self.assertEqual(result.eligibility_status.state, Availability.AVAILABLE)
        self.assertEqual(result.quality_status.state, Availability.UNAVAILABLE)
        self.assertEqual(result.quality.before.coverage, 0.0)
        self.assertEqual(result.quality.after.coverage, 0.0)
        self.assertIsNone(result.quality.before.score)
        self.assertIsNone(result.quality.after.score)
        self.assertTrue(np.isnan(result.heatmaps.before_scores).all())
        self.assertTrue(np.isnan(result.heatmaps.after_scores).all())
        self.assertFalse(result.heatmaps.before_coverage.any())
        self.assertFalse(result.heatmaps.after_coverage.any())

    def test_quality_and_both_heatmaps_share_one_analysis_mask_object(self):
        excluded = self.excluded.copy()
        excluded[25:35, 30:45] = True
        request = self.request(exclusion_mask=excluded)
        with patch("src.quality.score.compare", wraps=compare) as comparison, \
                patch("src.visualization.heatmap.block_scores", wraps=block_scores) as scores:
            result = self.pipeline.run(request, heatmaps=HeatmapOptions())
        quality_call = inspect.signature(compare).bind(
            *comparison.call_args.args, **comparison.call_args.kwargs,
        )
        self.assertIs(quality_call.arguments["eligible"], result.analysis_mask)
        self.assertEqual(scores.call_count, 2)
        for call in scores.call_args_list:
            score_call = inspect.signature(block_scores).bind(*call.args, **call.kwargs)
            self.assertIs(score_call.arguments["eligible"], result.analysis_mask)
        np.testing.assert_array_equal(result.eligibility_mask, ~excluded)

    def test_every_quality_sampling_footprint_stays_within_verified_pixels(self):
        excluded = self.excluded.copy()
        excluded[32, 40] = True
        result = self.pipeline.run(self.request(exclusion_mask=excluded))
        sampled = footprint_mask(result.analysis_mask, CLARITY_RADIUS)
        centers = np.argwhere(sampled)
        self.assertTrue(len(centers))
        # Sigma-2 automatic Gaussian kernels on float64 use radius 8, plus
        # Sobel radius 1: every retained sample needs an entire 19x19 footprint.
        for y, x in centers:
            self.assertGreaterEqual(y, 9)
            self.assertGreaterEqual(x, 9)
            self.assertLess(y + 9, self.image.shape[0])
            self.assertLess(x + 9, self.image.shape[1])
            self.assertTrue(result.eligibility_mask[y - 9:y + 10, x - 9:x + 10].all())

    def test_empirical_gaussian_and_clarity_support_match_guard_assumptions(self):
        impulse = np.zeros((65, 65), np.float64)
        impulse[32, 32] = 1.0
        # The clarity Gaussian window is fixed at 13x13 (radius 6), plus Sobel (1).
        blurred = cv2.GaussianBlur(impulse, (13, 13), 2.0)
        self.assertEqual(int(np.abs(np.argwhere(blurred != 0) - 32).max()), 6)
        self.assertEqual(CLARITY_RADIUS, 7)
        image = np.random.default_rng(811).integers(0, 256, (65, 65), dtype=np.uint8)
        changed = image.copy()
        changed[32, 32] = 255 - changed[32, 32]
        delta = np.abs(coherence_map(image) - coherence_map(changed))
        y, x = np.mgrid[:65, :65]
        distance = np.maximum(abs(y - 32), abs(x - 32))
        self.assertTrue((delta[distance == CLARITY_RADIUS] > 0).any())
        self.assertFalse((delta[distance > CLARITY_RADIUS] != 0).any())

    def test_complex_masks_are_invariant_with_independent_footprint_oracle(self):
        rng = np.random.default_rng(20261216)
        for shape in ((1, 1), (2, 5), (3, 3), (10, 10), (18, 18), (19, 19), (23, 29), (64, 80)):
            image = rng.integers(0, 256, shape, dtype=np.uint8)
            verified = np.ones(shape, bool)
            corners = verified.copy()
            corners[0, 0] = corners[-1, -1] = False
            adjacent = verified.copy()
            adjacent[shape[0] // 2:shape[0] // 2 + 2, shape[1] // 2:shape[1] // 2 + 2] = False
            disconnected = np.zeros(shape, bool)
            disconnected[:shape[0] // 2, :shape[1] // 2] = True
            disconnected[shape[0] // 2 + 2:, shape[1] // 2 + 2:] = True
            sparse = np.zeros(shape, bool)
            sparse[::3, ::3] = True
            masks = (verified, ~verified, corners, adjacent, disconnected, sparse)
            for case, raw in enumerate(masks):
                altered = image.copy()
                altered[~raw] = 255 - altered[~raw]
                for metric in ("clarity", "sharpness"):
                    with self.subTest(shape=shape, mask=case, metric=metric):
                        options = HeatmapOptions(block_size=7, metric=metric, min_coverage=0.1)
                        first = self.pipeline.run(self.request(image=image, exclusion_mask=~raw), heatmaps=options)
                        second = self.pipeline.run(self.request(image=altered, exclusion_mask=~raw), heatmaps=options)
                        self.assertEqual(first.quality, second.quality)
                        self.assertEqual(first.coverage, raw.mean())
                        if not raw.any():
                            self.assertIsNone(first.quality)
                            self.assertIsNone(first.heatmaps)
                            continue
                        # Independent boolean window oracle: no production erosion
                        # or filtering helper is used to construct expected support.
                        expected = np.lib.stride_tricks.sliding_window_view(
                            np.pad(raw, 9, constant_values=False), (19, 19),
                        ).all(axis=(-2, -1))
                        np.testing.assert_array_equal(
                            footprint_mask(first.analysis_mask, CLARITY_RADIUS), expected,
                        )
                        np.testing.assert_array_equal(first.eligibility_mask, raw)
                        self.assertEqual(first.analysis_coverage, first.analysis_mask.mean())
                        for field in ("before_scores", "after_scores", "before_coverage", "after_coverage"):
                            np.testing.assert_allclose(
                                getattr(first.heatmaps, field), getattr(second.heatmaps, field),
                                rtol=0, atol=0, equal_nan=True,
                            )

    def test_heatmap_partial_edge_coverage_counts_actual_pixels(self):
        image = self.image[:23, :29]
        for metric, radius in (("clarity", 7), ("sharpness", 1)):
            with self.subTest(metric=metric):
                result = self.pipeline.run(
                    self.request(image=image, exclusion_mask=np.zeros(image.shape, bool)),
                    heatmaps=HeatmapOptions(block_size=7, metric=metric, min_coverage=0.1),
                )
                supported = np.lib.stride_tricks.sliding_window_view(
                    np.pad(result.analysis_mask, radius, constant_values=False),
                    (2 * radius + 1, 2 * radius + 1),
                ).all(axis=(-2, -1))
                for row, col in np.ndindex(result.heatmaps.before_coverage.shape):
                    region = supported[row * 7:(row + 1) * 7, col * 7:(col + 1) * 7]
                    self.assertEqual(result.heatmaps.before_coverage[row, col], region.mean())

    def test_excluded_intensities_do_not_change_heatmap_scores(self):
        excluded = self.excluded.copy()
        excluded[:, 40:] = True
        altered = self.image.copy()
        altered[excluded] = 255 - altered[excluded]
        for metric in ("clarity", "sharpness"):
            with self.subTest(metric=metric):
                options = HeatmapOptions(block_size=8, metric=metric, min_coverage=0.25)
                first = self.pipeline.run(self.request(exclusion_mask=excluded), heatmaps=options)
                second = self.pipeline.run(
                    self.request(image=altered, exclusion_mask=excluded), heatmaps=options,
                )
                for field in ("before_scores", "after_scores", "before_coverage", "after_coverage"):
                    np.testing.assert_allclose(
                        getattr(first.heatmaps, field), getattr(second.heatmaps, field),
                        rtol=0, atol=0, equal_nan=True,
                    )
                for field in ("before_overlay", "after_overlay"):
                    np.testing.assert_array_equal(
                        getattr(first.heatmaps, field)[~excluded],
                        getattr(second.heatmaps, field)[~excluded],
                    )

    def test_inputs_and_noncontiguous_coordinates_are_unchanged(self):
        image = self.image[::2, ::2]
        excluded = self.excluded[::2, ::2]
        excluded[4:7, 6:9] = True
        original = image.copy()
        mask_before = excluded.copy()
        request = self.request(image=image, exclusion_mask=excluded)
        result = self.pipeline.run(request, heatmaps=HeatmapOptions(block_size=8))
        np.testing.assert_array_equal(image, original)
        np.testing.assert_array_equal(excluded, mask_before)
        np.testing.assert_array_equal(result.restoration.request.image, original)
        np.testing.assert_array_equal(result.restoration.restored, original)
        self.assertEqual(result.heatmaps.before_overlay.shape, (*image.shape, 3))
        self.assertEqual(result.heatmaps.after_overlay.shape, (*image.shape, 3))

    def test_classification_and_matching_are_explicitly_unavailable(self):
        result = self.pipeline.run(self.request())
        self.assertEqual(result.classification_source, ClassificationSource.MANUAL)
        self.assertEqual(result.automatic_classification_status.state, Availability.UNAVAILABLE)
        self.assertEqual(result.matching_status.state, Availability.UNAVAILABLE)
        self.assertTrue(result.automatic_classification_status.message)
        self.assertTrue(result.matching_status.message)

    def test_external_labels_are_provenance_and_not_automatic_predictions(self):
        request = self.request(damage_type=DamageType.NOISE, severity=Severity.MILD)
        result = self.pipeline.run(request, classification_source=ClassificationSource.EXTERNAL)
        self.assertEqual(result.classification_source, ClassificationSource.EXTERNAL)
        self.assertIs(result.restoration.request, request)
        self.assertEqual(result.automatic_classification_status.state, Availability.UNAVAILABLE)
        self.assertEqual(result.matching_status.state, Availability.UNAVAILABLE)

    def test_unsupported_classification_source_is_rejected(self):
        with self.assertRaises((TypeError, ValueError)):
            self.pipeline.run(self.request(), classification_source="automatic")

    def test_heatmaps_are_not_generated_unless_requested(self):
        with patch("src.visualization.heatmap.block_scores") as scores, \
                patch("src.visualization.heatmap.overlay") as rendering:
            result = self.pipeline.run(self.request())
        self.assertEqual(result.heatmap_status.state, Availability.NOT_REQUESTED)
        self.assertIsNone(result.heatmaps)
        scores.assert_not_called()
        rendering.assert_not_called()

    def test_optional_heatmaps_provide_scores_coverage_and_aligned_rgb(self):
        request = self.request()
        result = self.pipeline.run(request, heatmaps=HeatmapOptions(block_size=16))
        self.assertEqual(result.heatmap_status.state, Availability.AVAILABLE)
        heatmaps = result.heatmaps
        self.assertEqual(heatmaps.before_scores.shape, (4, 5))
        self.assertEqual(heatmaps.after_scores.shape, (4, 5))
        self.assertEqual(heatmaps.before_coverage.shape, (4, 5))
        self.assertEqual(heatmaps.after_coverage.shape, (4, 5))
        for rgb in (heatmaps.before_overlay, heatmaps.after_overlay):
            self.assertEqual(rgb.shape, (*request.image.shape, 3))
            self.assertEqual(rgb.dtype, np.uint8)
        np.testing.assert_allclose(heatmaps.before_scores, heatmaps.after_scores, equal_nan=True)

    def test_heatmaps_use_same_final_eligibility_for_both_images(self):
        excluded = self.excluded.copy()
        excluded[16:32, 24:40] = True
        request = self.request(exclusion_mask=excluded)
        with patch("src.visualization.heatmap.block_scores", wraps=block_scores) as scores:
            result = self.pipeline.run(request, heatmaps=HeatmapOptions(min_coverage=0.25))
        self.assertEqual(scores.call_count, 2)
        for call in scores.call_args_list:
            bound = inspect.signature(block_scores).bind(*call.args, **call.kwargs)
            self.assertIs(bound.arguments["eligible"], result.analysis_mask)
            self.assertEqual(bound.arguments["min_coverage"], 0.25)
        np.testing.assert_array_equal(result.eligibility_mask, ~result.restoration.exclusion_mask)

    def test_excluded_heatmap_blocks_remain_nan_and_unscored(self):
        excluded = self.excluded.copy()
        excluded[:32, :32] = True
        result = self.pipeline.run(self.request(exclusion_mask=excluded), heatmaps=HeatmapOptions())
        for scores, coverage in ((result.heatmaps.before_scores, result.heatmaps.before_coverage),
                                 (result.heatmaps.after_scores, result.heatmaps.after_coverage)):
            self.assertTrue(np.isnan(scores[:2, :2]).all())
            self.assertTrue((coverage[:2, :2] == 0).all())

    def test_unscorable_heatmaps_remain_unavailable_without_fake_scores(self):
        image = np.arange(9, dtype=np.uint8).reshape(3, 3)
        request = self.request(image=image, exclusion_mask=np.zeros(image.shape, bool))
        result = self.pipeline.run(request, heatmaps=HeatmapOptions(block_size=4))
        self.assertEqual(result.heatmap_status.state, Availability.UNAVAILABLE)
        self.assertIsNotNone(result.heatmaps)
        self.assertTrue(np.isnan(result.heatmaps.before_scores).all())
        self.assertTrue(np.isnan(result.heatmaps.after_scores).all())

    def test_sharpness_heatmaps_share_one_color_scale(self):
        request = self.request(damage_type=DamageType.NOISE, severity=Severity.MILD)
        restored = RestorationResult(request, (request.image // 2).astype(np.uint8), self.excluded)
        pipeline, _ = self.pipeline_returning(restored)
        with patch("src.visualization.heatmap.overlay", wraps=overlay) as rendering:
            result = pipeline.run(request, heatmaps=HeatmapOptions(metric="sharpness"))
        self.assertEqual(rendering.call_count, 2)
        bounds = []
        for call in rendering.call_args_list:
            bound = inspect.signature(overlay).bind(*call.args, **call.kwargs)
            bound.apply_defaults()
            bounds.append((bound.arguments["vmin"], bound.arguments["vmax"]))
        self.assertEqual(bounds[0], bounds[1])
        self.assertEqual(bounds[0], (result.heatmaps.vmin, result.heatmaps.vmax))
        maximum = np.nanmax(np.concatenate((result.heatmaps.before_scores.ravel(),
                                            result.heatmaps.after_scores.ravel())))
        self.assertGreaterEqual(result.heatmaps.vmax, maximum)

    def test_heatmap_output_arrays_are_immutable(self):
        result = self.pipeline.run(self.request(), heatmaps=HeatmapOptions())
        for name in ("before_scores", "after_scores", "before_coverage", "after_coverage",
                     "before_overlay", "after_overlay"):
            array = getattr(result.heatmaps, name)
            with self.subTest(field=name):
                self.assertFalse(array.flags.writeable)
                with self.assertRaises(ValueError):
                    array.flat[0] = 0
                with self.assertRaises(ValueError):
                    array.setflags(write=True)

    def test_invalid_heatmap_options_are_rejected(self):
        for kwargs in ({"block_size": 3}, {"block_size": True}, {"metric": "invented"},
                       {"min_coverage": 0.0}, {"min_coverage": 1.01},
                       {"min_coverage": float("nan")}, {"alpha": -0.1},
                       {"alpha": 1.1}, {"alpha": float("nan")}):
            with self.subTest(options=kwargs):
                with self.assertRaises((TypeError, ValueError)):
                    HeatmapOptions(**kwargs)

    def test_unexpected_restoration_failure_is_chained_and_sanitized(self):
        cause = RuntimeError("sensitive-pixel-data must not be in the public message")
        restorer = SimpleNamespace(restore=Mock(side_effect=cause))
        pipeline = IntegrationPipeline(restorer=restorer)
        error = self.assert_failure("restoration", lambda: pipeline.run(self.request()), cause)
        self.assertNotIn("sensitive-pixel-data", str(error))

    def test_unexpected_quality_failure_is_not_reported_as_unavailability(self):
        for cause in (RuntimeError("unexpected quality failure"), ValueError("unexpected failure")):
            with self.subTest(error_type=type(cause).__name__):
                with patch("src.quality.score.compare", side_effect=cause):
                    self.assert_failure("quality", lambda: self.pipeline.run(self.request()), cause)

    def test_metric_value_error_with_full_support_is_not_silently_unavailable(self):
        with patch("src.quality.metrics.sharpness", side_effect=ValueError("dependency fault")):
            self.assert_failure("quality", lambda: self.pipeline.run(self.request()))

    def test_unsupported_quality_footprint_does_not_invoke_metric_backends(self):
        image = np.arange(100, dtype=np.uint8).reshape(10, 10)
        request = self.request(image=image, exclusion_mask=np.zeros(image.shape, bool))
        with patch("src.quality.metrics.sharpness", side_effect=ValueError("backend fault")) as metric:
            result = self.pipeline.run(request)
        metric.assert_not_called()
        self.assertEqual(result.quality_status.state, Availability.UNAVAILABLE)
        self.assertIsNone(result.quality.before.score)
        self.assertIsNone(result.quality.after.score)

    def test_quality_cannot_return_reference_metrics_without_a_reference(self):
        valid = self.pipeline.run(self.request()).quality
        for field in ("psnr_before", "psnr_after", "ssim_before", "ssim_after"):
            with self.subTest(field=field):
                malformed = replace(valid, **{field: 1.0})
                with patch("src.quality.score.compare", return_value=malformed):
                    self.assert_failure("quality", lambda: self.pipeline.run(self.request()))

    def test_quality_rejects_nonfinite_or_out_of_range_scores(self):
        valid = self.pipeline.run(self.request()).quality
        for score in (float("nan"), float("inf"), -0.1, 100.1):
            with self.subTest(score=score):
                report = replace(valid.before, score=score)
                malformed = replace(valid, before=report, after=report)
                with patch("src.quality.score.compare", return_value=malformed):
                    self.assert_failure("quality", lambda: self.pipeline.run(self.request()))

    def test_quality_rejects_coverage_that_does_not_match_eligibility(self):
        valid = self.pipeline.run(self.request()).quality
        for field in ("before", "after"):
            for coverage in (float("nan"), float("inf"), -0.1, 1.1, 0.5):
                with self.subTest(report=field, coverage=coverage):
                    report = replace(getattr(valid, field), coverage=coverage)
                    malformed = replace(valid, **{field: report})
                    with patch("src.quality.score.compare", return_value=malformed):
                        self.assert_failure("quality", lambda: self.pipeline.run(self.request()))

    def test_quality_rejects_missing_or_nonfinite_raw_metrics_on_scored_reports(self):
        valid = self.pipeline.run(self.request()).quality
        for field in ("sharpness", "contrast", "noise_sigma", "ridge_clarity"):
            for value in (None, float("nan"), float("inf")):
                with self.subTest(metric=field, value=value):
                    report = replace(valid.before, **{field: value})
                    malformed = replace(valid, before=report)
                    with patch("src.quality.score.compare", return_value=malformed):
                        self.assert_failure("quality", lambda: self.pipeline.run(self.request()))

    def test_quality_rejects_mixed_before_after_score_availability(self):
        valid = self.pipeline.run(self.request()).quality
        malformed = replace(valid, after=QualityReport(coverage=valid.after.coverage))
        with patch("src.quality.score.compare", return_value=malformed):
            self.assert_failure("quality", lambda: self.pipeline.run(self.request()))

    def test_quality_cannot_claim_scores_without_the_required_footprint(self):
        valid = self.pipeline.run(self.request()).quality
        tiny = np.arange(9, dtype=np.uint8).reshape(3, 3)
        request = self.request(image=tiny, exclusion_mask=np.zeros(tiny.shape, bool))
        malformed = replace(valid, before=replace(valid.before, coverage=0.0),
                            after=replace(valid.after, coverage=0.0))
        with patch("src.quality.score.compare", return_value=malformed) as comparison:
            result = self.pipeline.run(request)
        comparison.assert_not_called()
        self.assertEqual(result.quality_status.state, Availability.UNAVAILABLE)
        self.assertIsNone(result.quality.before.score)
        self.assertIsNone(result.quality.after.score)

    def test_unscored_quality_reports_cannot_contain_misleading_metric_values(self):
        tiny = np.arange(9, dtype=np.uint8).reshape(3, 3)
        request = self.request(image=tiny, exclusion_mask=np.zeros(tiny.shape, bool))
        valid = self.pipeline.run(request).quality
        malformed = replace(valid, before=replace(valid.before, sharpness=0.0))
        with patch("src.quality.score.compare", return_value=malformed) as comparison:
            result = self.pipeline.run(request)
        comparison.assert_not_called()
        self.assertIsNone(result.quality.before.sharpness)
        self.assertIsNone(result.quality.after.sharpness)

    def test_unexpected_heatmap_generation_failure_is_chained(self):
        cause = RuntimeError("unexpected block score failure")
        with patch("src.visualization.heatmap.block_scores", side_effect=cause):
            self.assert_failure("heatmap", lambda: self.pipeline.run(
                self.request(), heatmaps=HeatmapOptions()), cause)

    def test_unexpected_heatmap_rendering_failure_is_chained(self):
        cause = RuntimeError("unexpected rendering failure")
        with patch("src.visualization.heatmap.overlay", side_effect=cause):
            self.assert_failure("heatmap", lambda: self.pipeline.run(
                self.request(), heatmaps=HeatmapOptions()), cause)

    def test_heatmap_rejects_invalid_coverage_values(self):
        scores, coverage = self.heatmap_arrays()
        for value in (float("nan"), float("inf"), -0.1, 1.1):
            with self.subTest(coverage=value):
                invalid = coverage.copy()
                invalid[1, 1] = value
                with patch("src.visualization.heatmap.block_scores", return_value=(scores, invalid)):
                    self.assert_failure("heatmap", lambda: self.pipeline.run(
                        self.request(), heatmaps=HeatmapOptions()))

    def test_heatmap_before_after_coverage_must_match(self):
        scores, coverage = self.heatmap_arrays()
        different = coverage.copy()
        different[1, 1] = 0.75
        with patch("src.visualization.heatmap.block_scores",
                   side_effect=[(scores, coverage), (scores, different)]):
            self.assert_failure("heatmap", lambda: self.pipeline.run(
                self.request(), heatmaps=HeatmapOptions()))

    def test_heatmaps_cannot_claim_coverage_inside_fully_excluded_blocks(self):
        excluded = self.excluded.copy()
        excluded[:32, :32] = True
        request = self.request(exclusion_mask=excluded)
        # Internally consistent before/after arrays can still contradict the mask.
        scores = np.full((4, 5), 0.8, np.float64)
        coverage = np.ones((4, 5), np.float64)
        with patch("src.visualization.heatmap.block_scores", return_value=(scores, coverage)), \
                patch("src.visualization.heatmap.overlay") as rendering:
            self.assert_failure("heatmap", lambda: self.pipeline.run(request, heatmaps=HeatmapOptions()))
        rendering.assert_not_called()

    def test_heatmap_rejects_infinite_or_out_of_range_clarity_scores(self):
        scores, coverage = self.heatmap_arrays()
        for value in (float("inf"), float("-inf"), -0.1, 1.1):
            with self.subTest(score=value):
                invalid = scores.copy()
                invalid[1, 1] = value
                with patch("src.visualization.heatmap.block_scores", return_value=(invalid, coverage)):
                    self.assert_failure("heatmap", lambda: self.pipeline.run(
                        self.request(), heatmaps=HeatmapOptions()))

    def test_heatmap_nan_availability_must_match_eligible_block_coverage(self):
        scores, coverage = self.heatmap_arrays()
        for index, value in (((1, 1), np.nan), ((0, 0), 0.5)):
            with self.subTest(block=index, score=value):
                invalid = scores.copy()
                invalid[index] = value
                with patch("src.visualization.heatmap.block_scores", return_value=(invalid, coverage)):
                    self.assert_failure("heatmap", lambda: self.pipeline.run(
                        self.request(), heatmaps=HeatmapOptions()))

    def test_heatmap_sharpness_scores_cannot_be_negative(self):
        scores, coverage = self.heatmap_arrays(metric="sharpness")
        invalid = scores.copy()
        invalid[1, 1] = -0.1
        with patch("src.visualization.heatmap.block_scores", return_value=(invalid, coverage)):
            self.assert_failure("heatmap", lambda: self.pipeline.run(
                self.request(), heatmaps=HeatmapOptions(metric="sharpness")))

    def test_unexpected_eligibility_error_is_not_reported_as_unavailability(self):
        cause = ValueError("broken mask implementation")

        class BrokenEligibilityResult(RestorationResult):
            def matching_mask(self):
                raise cause

        request = self.request()
        restored = BrokenEligibilityResult(request, request.image, self.excluded)
        pipeline, _ = self.pipeline_returning(restored)
        with patch("src.quality.score.compare") as comparison:
            self.assert_failure("eligibility", lambda: pipeline.run(request), cause)
        comparison.assert_not_called()

    def test_fully_excluded_backend_error_is_not_expected_unavailability(self):
        cause = ValueError("backend failed")

        class BrokenEligibilityResult(RestorationResult):
            def matching_mask(self):
                raise cause

        request = self.request(exclusion_mask=np.ones(self.image.shape, bool))
        restored = BrokenEligibilityResult(request, request.image, request.exclusion_mask)
        pipeline, _ = self.pipeline_returning(restored)
        self.assert_failure("eligibility", lambda: pipeline.run(request), cause)

    def test_eligibility_cannot_mark_excluded_pixels_as_valid(self):
        class AllClearResult(RestorationResult):
            def matching_mask(self):
                return np.ones(self.restored.shape, bool)

        excluded = self.excluded.copy()
        excluded[10:20, 20:30] = True
        request = self.request(exclusion_mask=excluded)
        pipeline, _ = self.pipeline_returning(AllClearResult(request, request.image, excluded))
        with patch("src.quality.score.compare") as comparison:
            self.assert_failure("eligibility", lambda: pipeline.run(request))
        comparison.assert_not_called()

    def test_malformed_eligibility_masks_are_rejected(self):
        request = self.request()
        for returned in (np.ones(self.image.shape, np.uint8), np.ones((2, 2), bool),
                         np.zeros(self.image.shape, bool)):
            with self.subTest(shape=returned.shape, dtype=returned.dtype):
                class MalformedEligibilityResult(RestorationResult):
                    def matching_mask(self):
                        return returned

                restored = MalformedEligibilityResult(request, request.image, self.excluded)
                pipeline, _ = self.pipeline_returning(restored)
                self.assert_failure("eligibility", lambda: pipeline.run(request))

    def test_bypassed_mutable_request_arrays_are_rejected_before_processing(self):
        for field in ("image", "damage_mask", "exclusion_mask"):
            with self.subTest(field=field):
                request = self.request(damage_type=DamageType.NOISE, severity=Severity.MILD,
                                       damage_mask=~self.excluded)
                object.__setattr__(request, field, getattr(request, field).copy())
                restorer = SimpleNamespace(restore=Mock())
                pipeline = IntegrationPipeline(restorer=restorer)
                with self.assertRaises((TypeError, ValueError)):
                    pipeline.run(request)
                restorer.restore.assert_not_called()

    def test_integration_result_representations_do_not_dump_image_arrays(self):
        result = self.pipeline.run(self.request(), heatmaps=HeatmapOptions())
        self.assertNotIn("array(", repr(result))
        self.assertNotIn("array(", repr(result.heatmaps))

    def test_fresh_package_import_has_no_gui_or_filesystem_writes(self):
        code = textwrap.dedent("""\
            import os
            import sys
            import cv2
            import numpy

            writing_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
            mutations = {'os.mkdir', 'os.remove', 'os.rmdir', 'os.rename',
                         'os.link', 'os.symlink', 'os.truncate'}

            def reject_filesystem_writes(event, arguments):
                if event in mutations:
                    raise AssertionError('Filesystem mutation during package import: ' + event)
                if event == 'open':
                    mode, flags = arguments[1], arguments[2]
                    if ((isinstance(mode, str) and any(letter in mode for letter in 'wax+'))
                            or (isinstance(flags, int) and flags & writing_flags)):
                        raise AssertionError('File write during package import')

            sys.addaudithook(reject_filesystem_writes)
            import src.integration
            assert 'PySide6' not in sys.modules, 'Package import loaded PySide6'
            assert 'matplotlib' not in sys.modules, 'Package import loaded matplotlib'
            assert 'tkinter' not in sys.modules, 'Package import loaded tkinter'
            """)
        completed = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
