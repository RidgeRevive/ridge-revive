"""Automatic classification adapter, prediction handoff and pipeline provenance.

The classifier is replaced by a local stand-in that returns real
``DamagePrediction`` objects; no PyTorch install or trained weights are needed.
"""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.classification.prediction import DamagePrediction
from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.integration import (
    DEFAULT_CLASSIFIER_PATH, DEFAULT_LOCALIZER_PATH, Availability, ClassificationSource,
    DamageClassifierService, IntegrationError, IntegrationPipeline,
    describe_restoration, render_damage_heatmap, request_from_prediction,
)
from src.integration.classification import (
    LOCALIZER_CONNECTED, LOCALIZER_FAILED, LOCALIZER_MISSING, LOCALIZER_NOT_LOADED,
    LOCALIZER_UNSUPPORTED,
    REASON_INFERENCE_FAILED, REASON_INVALID_OUTPUT, REASON_MODEL_INVALID, REASON_MODEL_MISSING,
    REASON_READY, REASON_TORCH_MISSING, localization_status,
)


def ridges(shape=(96, 112), seed=0) -> np.ndarray:
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    noise = np.random.default_rng(seed).normal(0, 14, shape)
    return np.clip(128 + 70*np.sin(xx*.7 + yy*.2) + noise, 0, 255).astype(np.uint8)


class FakeClassifier:
    def __init__(self, make):
        self.make = make
        self.calls = 0

    def predict(self, image):
        self.calls += 1
        return self.make(image)


def unlocalized(kind=DamageType.NOISE, severity=Severity.MODERATE, confidence=.87):
    return lambda image: DamagePrediction.unlocalized(image.shape, kind, severity, confidence)


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.model = Path(self.temp.name)/"damage_classifier.pt"
        self.model.write_bytes(b"weights")
        self.built = []

    def tearDown(self):
        self.temp.cleanup()

    def service(self, make=unlocalized(), path=None):
        def factory(path, device):
            self.assertEqual(device, "cpu")
            classifier = FakeClassifier(make)
            self.built.append(classifier)
            return classifier
        return DamageClassifierService(self.model if path is None else path, factory=factory)

    def test_successful_prediction_loads_the_model_once(self):
        service = self.service()
        image = ridges()
        original = image.copy()
        first = service.classify(image)
        second = service.classify(ridges(seed=1))
        self.assertTrue(first.available)
        self.assertEqual(first.status.state, Availability.AVAILABLE)
        self.assertEqual(first.reason, REASON_READY)
        self.assertEqual(first.prediction.damage_type, DamageType.NOISE)
        self.assertEqual(first.prediction.severity, Severity.MODERATE)
        self.assertAlmostEqual(first.prediction.confidence, .87)
        self.assertIn("87%", first.status.message)
        self.assertTrue(second.available)
        # One model for every image.
        self.assertEqual(service.load_count, 1)
        self.assertEqual(len(self.built), 1)
        self.assertEqual(self.built[0].calls, 2)
        np.testing.assert_array_equal(image, original)

    def test_missing_model_is_reported_without_loading_or_predicting(self):
        service = self.service(path=Path(self.temp.name)/"absent.pt")
        outcome = service.classify(ridges())
        self.assertFalse(outcome.available)
        self.assertIsNone(outcome.prediction)
        self.assertEqual(outcome.status.state, Availability.UNAVAILABLE)
        self.assertEqual(outcome.reason, REASON_MODEL_MISSING)
        self.assertIn("damage_classifier.pt", outcome.status.message)
        self.assertEqual(self.built, [])
        self.assertEqual(service.preflight().reason, REASON_MODEL_MISSING)

    def test_missing_pytorch_is_reported(self):
        service = DamageClassifierService(self.model)
        with patch("src.integration.classification._torch_installed", return_value=False):
            outcome = service.classify(ridges())
        self.assertEqual(outcome.reason, REASON_TORCH_MISSING)
        self.assertIsNone(outcome.prediction)
        self.assertIn("PyTorch", outcome.status.message)

    def test_invalid_model_is_reported_once_and_can_be_retried(self):
        attempts = []

        def broken(path, device):
            attempts.append(path)
            raise RuntimeError(f"unexpected key in {path}")

        service = DamageClassifierService(self.model, factory=broken)
        first = service.classify(ridges())
        second = service.classify(ridges(seed=1))
        for outcome in (first, second):
            self.assertFalse(outcome.available)
            self.assertIsNone(outcome.prediction)
            self.assertEqual(outcome.reason, REASON_MODEL_INVALID)
            self.assertEqual(outcome.detail, "RuntimeError")
            # The local path never reaches the displayed message.
            self.assertNotIn(str(self.temp.name), outcome.status.message)
        self.assertEqual(len(attempts), 1)
        service.reload()
        service.classify(ridges())
        self.assertEqual(len(attempts), 2)

    def test_real_adapter_with_a_corrupt_checkpoint_never_predicts(self):
        # With PyTorch installed this is an unreadable checkpoint; without it,
        # the adapter reports the missing dependency. Neither yields labels.
        service = DamageClassifierService(self.model)
        outcome = service.classify(ridges())
        self.assertFalse(outcome.available)
        self.assertIsNone(outcome.prediction)
        self.assertIn(outcome.reason, (REASON_TORCH_MISSING, REASON_MODEL_INVALID))

    def test_inference_failure_and_invalid_output_produce_no_prediction(self):
        def fails(image):
            raise MemoryError()

        outcome = self.service(fails).classify(ridges())
        self.assertEqual(outcome.status.state, Availability.FAILED)
        self.assertEqual(outcome.reason, REASON_INFERENCE_FAILED)
        self.assertIsNone(outcome.prediction)
        outcome = self.service(lambda image: ("noise", "mild")).classify(ridges())
        self.assertEqual(outcome.reason, REASON_INVALID_OUTPUT)
        self.assertIsNone(outcome.prediction)
        misaligned = self.service(lambda image: DamagePrediction.unlocalized((8, 8), DamageType.BLUR,
                                                                             Severity.MILD, .5))
        self.assertEqual(misaligned.classify(ridges()).reason, REASON_INVALID_OUTPUT)

    def test_invalid_images_are_rejected_before_classification(self):
        service = self.service()
        with self.assertRaises(TypeError):
            service.classify(ridges().astype(np.float32))
        with self.assertRaises(ValueError):
            service.classify(np.zeros((4, 4, 3), np.uint8))
        self.assertEqual(self.built, [])


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.image = ridges()
        self.pipeline = IntegrationPipeline()

    def test_unknown_localization_never_verifies_pixels(self):
        prediction = DamagePrediction.unlocalized(self.image.shape, DamageType.BLUR, Severity.MILD, .9)
        # The classifier's all-False exclusions are not a verification.
        self.assertFalse(prediction.exclusion_mask.any())
        unverified = np.ones(self.image.shape, bool)
        request = request_from_prediction(self.image, prediction, verification_exclusion=unverified)
        self.assertTrue(request.exclusion_mask.all())
        self.assertIsNone(request.damage_mask)
        result = self.pipeline.run(request, classification_source=ClassificationSource.AUTOMATIC,
                                   prediction=prediction, matching=True)
        # Fully excluded fingerprint: nothing is scored or matched.
        self.assertIs(result.restoration.request, request)
        self.assertIsNone(result.eligibility_mask)
        self.assertIsNone(result.quality)
        self.assertEqual(result.matching_status.state, Availability.UNAVAILABLE)
        self.assertIn("no verified pixels", result.matching_status.message)
        np.testing.assert_array_equal(result.restoration.restored, self.image)

    def test_automatic_request_keeps_masks_separate_and_coordinates_unchanged(self):
        damage = np.zeros(self.image.shape, bool)
        damage[30:36, :] = True
        excluded = np.zeros(self.image.shape, bool)
        excluded[:, :8] = True
        prediction = DamagePrediction(DamageType.SCRATCH, Severity.MODERATE, damage, excluded, .7)
        verification = np.zeros(self.image.shape, bool)
        verification[-4:, :] = True
        request = request_from_prediction(self.image, prediction, verification_exclusion=verification)
        np.testing.assert_array_equal(request.damage_mask, damage)
        np.testing.assert_array_equal(request.exclusion_mask, excluded | damage | verification)
        self.assertEqual(request.image.shape, self.image.shape)
        np.testing.assert_array_equal(request.image, self.image)
        self.assertIsNot(request.damage_mask, request.exclusion_mask)
        result = self.pipeline.run(request, classification_source=ClassificationSource.AUTOMATIC,
                                   prediction=prediction, matching=True)
        self.assertEqual(result.classification_source, ClassificationSource.AUTOMATIC)
        self.assertEqual(result.automatic_classification_status.state, Availability.AVAILABLE)
        self.assertIn("70%", result.automatic_classification_status.message)
        self.assertIs(result.prediction, prediction)
        self.assertEqual(result.localization_status.state, Availability.AVAILABLE)
        self.assertEqual(result.matching_status.state, Availability.AVAILABLE)
        np.testing.assert_array_equal(result.eligibility_mask, ~(excluded | damage | verification))
        # Scratch pixels are excluded, never synthesized.
        np.testing.assert_array_equal(result.restoration.restored, self.image)

    def test_unlocalized_scratch_blocks_matching(self):
        prediction = DamagePrediction.unlocalized(self.image.shape, DamageType.SCRATCH, Severity.SEVERE, .8)
        request = request_from_prediction(self.image, prediction,
                                          verification_exclusion=np.zeros(self.image.shape, bool))
        self.assertTrue(request.exclusion_mask.all())
        result = self.pipeline.run(request, classification_source=ClassificationSource.AUTOMATIC,
                                   prediction=prediction, matching=True)
        self.assertEqual(result.localization_status.state, Availability.UNAVAILABLE)
        self.assertEqual(result.matching_status.state, Availability.UNAVAILABLE)
        self.assertIn("localization", result.matching_status.message)
        self.assertIsNone(result.eligibility_mask)
        self.assertIn(result.localization_status.message, result.warnings)

    def test_needs_review_blocks_matching_until_a_person_decides(self):
        prediction = DamagePrediction.unlocalized(self.image.shape, DamageType.SCRATCH, Severity.MILD, .55,
                                                  needs_review=True)
        verification = np.zeros(self.image.shape, bool)
        request = request_from_prediction(self.image, prediction, verification_exclusion=verification)
        self.assertTrue(request.exclusion_mask.all())
        result = self.pipeline.run(request, classification_source=ClassificationSource.AUTOMATIC,
                                   prediction=prediction, matching=True)
        self.assertEqual(result.matching_status.state, Availability.UNAVAILABLE)
        self.assertIn("review", result.matching_status.message)
        self.assertIn(result.matching_status.message, result.warnings)
        # Once the user picks labels, the manual request is matched on its own masks.
        reviewed = RestorationRequest(self.image, DamageType.NOISE, Severity.MILD, None, verification)
        manual = self.pipeline.run(reviewed, prediction=prediction, matching=True)
        self.assertEqual(manual.classification_source, ClassificationSource.MANUAL)
        self.assertEqual(manual.matching_status.state, Availability.AVAILABLE)

    def test_automatic_provenance_requires_its_real_prediction(self):
        prediction = DamagePrediction.unlocalized(self.image.shape, DamageType.NOISE, Severity.MILD, .6)
        verification = np.zeros(self.image.shape, bool)
        request = request_from_prediction(self.image, prediction, verification_exclusion=verification)
        with self.assertRaises(ValueError):
            self.pipeline.run(request, classification_source=ClassificationSource.AUTOMATIC)
        relabelled = RestorationRequest(self.image, DamageType.BLUR, Severity.MILD, None, verification)
        with self.assertRaises(ValueError):
            self.pipeline.run(relabelled, classification_source=ClassificationSource.AUTOMATIC,
                              prediction=prediction)
        damage = np.zeros(self.image.shape, bool)
        damage[5:9, 5:9] = True
        localized = DamagePrediction(DamageType.NOISE, Severity.MILD, damage, damage.copy(), .6)
        dropped = RestorationRequest(self.image, DamageType.NOISE, Severity.MILD, damage,
                                     np.zeros(self.image.shape, bool))
        with self.assertRaises(ValueError):
            # The prediction's exclusions were discarded.
            self.pipeline.run(dropped, classification_source=ClassificationSource.AUTOMATIC,
                              prediction=localized)
        with self.assertRaises(TypeError):
            self.pipeline.run(request, classification_source=ClassificationSource.AUTOMATIC,
                              prediction="noise")

    def test_manual_override_is_recorded_as_manual(self):
        prediction = DamagePrediction.unlocalized(self.image.shape, DamageType.NOISE, Severity.MILD, .6)
        request = RestorationRequest(self.image, DamageType.LOW_CONTRAST, Severity.MILD, None,
                                     np.zeros(self.image.shape, bool))
        result = self.pipeline.run(request, prediction=prediction)
        self.assertEqual(result.classification_source, ClassificationSource.MANUAL)
        self.assertEqual(result.automatic_classification_status.state, Availability.UNAVAILABLE)
        self.assertIn("changed by the user", result.automatic_classification_status.message)
        self.assertIs(result.prediction, prediction)

    def test_restorer_must_return_the_same_request_object(self):
        prediction = DamagePrediction.unlocalized(self.image.shape, DamageType.NOISE, Severity.MILD, .6)
        request = request_from_prediction(self.image, prediction,
                                          verification_exclusion=np.zeros(self.image.shape, bool))

        class Swapping:
            def restore(self, received):
                copy = RestorationRequest(received.image, received.damage_type, received.severity,
                                          received.damage_mask, received.exclusion_mask)
                return RestorationResult(copy, copy.image, np.zeros(copy.image.shape, bool))

        with self.assertRaises(IntegrationError) as caught:
            IntegrationPipeline(Swapping()).run(request, classification_source=ClassificationSource.AUTOMATIC,
                                                prediction=prediction)
        self.assertEqual(caught.exception.stage, "restoration")

    def test_matching_status_reflects_the_request(self):
        request = RestorationRequest(self.image, DamageType.NOISE, Severity.MILD, None,
                                     np.zeros(self.image.shape, bool))
        self.assertEqual(self.pipeline.run(request).matching_status.state, Availability.UNAVAILABLE)
        ready = self.pipeline.run(request, matching=True)
        self.assertEqual(ready.matching_status.state, Availability.AVAILABLE)
        self.assertNotIn(ready.matching_status.message, ready.warnings)
        with self.assertRaises(TypeError):
            self.pipeline.run(request, matching="yes")

    def test_localization_status_never_invents_a_mask(self):
        self.assertEqual(localization_status(DamageType.CLEAN, None).state, Availability.NOT_REQUESTED)
        self.assertEqual(localization_status(DamageType.BLUR, None).state, Availability.UNAVAILABLE)
        empty = np.zeros((4, 4), bool)
        self.assertEqual(localization_status(DamageType.SCRATCH, empty).state, Availability.UNAVAILABLE)
        empty[1, 1] = True
        self.assertEqual(localization_status(DamageType.SCRATCH, empty).state, Availability.AVAILABLE)


class RestorationPlanTests(unittest.TestCase):
    def plan(self, kind, severity):
        image = ridges((16, 16))
        return describe_restoration(RestorationRequest(image, kind, severity, None, np.zeros(image.shape, bool)))

    def test_plan_comes_from_the_restoration_strategy(self):
        self.assertEqual(self.plan(DamageType.NOISE, Severity.MODERATE).method, "noise")
        self.assertEqual(self.plan(DamageType.BLUR, Severity.MODERATE).method, "blur")
        # Severe blur is regrown from the context, not sharpened.
        self.assertEqual(self.plan(DamageType.BLUR, Severity.SEVERE).method, "ridge_reconstruction")
        self.assertEqual(self.plan(DamageType.LOW_CONTRAST, Severity.MILD).method, "contrast")
        for kind, severity in ((DamageType.CLEAN, Severity.NONE), (DamageType.SCRATCH, Severity.MILD),
                               (DamageType.PARTIAL_MISSING, Severity.SEVERE)):
            plan = self.plan(kind, severity)
            self.assertFalse(plan.edits_pixels)
            self.assertEqual(plan.method, "none")


class DamageHeatmapHookTests(unittest.TestCase):
    def setUp(self):
        self.image = ridges((32, 40))
        self.damage = np.zeros(self.image.shape, bool)
        self.damage[10:14, :] = True
        self.excluded = self.damage.copy()

    def test_no_localization_means_no_damage_heatmap(self):
        outcome = render_damage_heatmap(self.image, None, self.excluded)
        self.assertEqual(outcome.status.state, Availability.UNAVAILABLE)
        self.assertIsNone(outcome.overlay)

    def test_missing_module_is_reported(self):
        with patch("src.integration.damage_view._provider", return_value=None):
            outcome = render_damage_heatmap(self.image, self.damage, self.excluded)
        self.assertEqual(outcome.status.state, Availability.UNAVAILABLE)
        self.assertIsNone(outcome.overlay)

    def test_provider_output_is_validated(self):
        with patch("src.integration.damage_view._provider", return_value=lambda *a: np.zeros((2, 2, 3), np.uint8)):
            self.assertEqual(render_damage_heatmap(self.image, self.damage, self.excluded).status.state,
                             Availability.FAILED)

        def provider(image, damage, excluded):
            image[:] = 0  # Writes to its private copy only.
            return np.dstack([damage.astype(np.uint8)*255]*3)

        before = self.image.copy()
        with patch("src.integration.damage_view._provider", return_value=provider):
            outcome = render_damage_heatmap(self.image, self.damage, self.excluded)
        self.assertEqual(outcome.status.state, Availability.AVAILABLE)
        self.assertFalse(outcome.overlay.flags.writeable)
        self.assertEqual(outcome.overlay.shape, (*self.image.shape, 3))
        np.testing.assert_array_equal(self.image, before)


class LocalizerWiringTests(unittest.TestCase):
    """The default factory attaches TorchDamageLocalizer only when every piece is there."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.model = root/"damage_classifier.pt"
        self.model.write_bytes(b"weights")
        self.localizer = root/"damage_localizer.pt"
        self.localizer.write_bytes(b"localizer")
        self.calls = []

    def tearDown(self):
        self.temp.cleanup()

    def fake_modules(self, *, keyword=True, loader=True, loader_fails=False):
        calls = self.calls

        def predict(self, image):
            mask = None if self.localizer is None else self.localizer.localize(
                image, DamageType.SCRATCH, Severity.MILD)
            if mask is None:
                return DamagePrediction.unlocalized(image.shape, DamageType.SCRATCH, Severity.MILD, .8)
            return DamagePrediction(DamageType.SCRATCH, Severity.MILD, mask,
                                    np.zeros(image.shape, np.bool_), .8)

        if keyword:
            def init(self, weights, image_size=128, device="cpu", localizer=None):
                self.localizer = localizer
                calls.append(("classifier", weights, device, localizer is not None))
        else:
            def init(self, weights, image_size=128, device="cpu"):
                self.localizer = None
                calls.append(("classifier", weights, device, False))
        classifier = type("TorchDamageClassifier", (), {"__init__": init, "predict": predict})

        class TorchDamageLocalizer:
            def __init__(self, weights, device="cpu"):
                if loader_fails:
                    raise RuntimeError("bad checkpoint")
                calls.append(("localizer", weights, device))

            def localize(self, image, damage_type, severity):
                mask = np.zeros(image.shape, np.bool_)
                mask[10:20, 10:40] = True
                return mask

        inference = types.ModuleType("src.classification.inference")
        inference.TorchDamageClassifier = classifier
        package = types.ModuleType("src.classification")
        package.TorchDamageClassifier = classifier
        if loader:
            package.TorchDamageLocalizer = TorchDamageLocalizer
        return patch.dict(sys.modules, {"src.classification.inference": inference,
                                        "src.classification": package})

    def classify(self, localizer_path="default", **modules):
        path = self.localizer if localizer_path == "default" else localizer_path
        service = DamageClassifierService(self.model, localizer_path=path)
        with self.fake_modules(**modules), \
                patch("src.integration.classification._torch_installed", return_value=True):
            outcome = service.classify(ridges())
        self.assertTrue(outcome.available)
        return service, outcome.prediction

    def test_default_localizer_sits_next_to_classifier(self):
        self.assertEqual(DEFAULT_LOCALIZER_PATH.parent, DEFAULT_CLASSIFIER_PATH.parent)
        self.assertEqual(DEFAULT_LOCALIZER_PATH.name, "damage_localizer.pt")

    def test_localizer_object_is_built_on_cpu_and_passed(self):
        service, prediction = self.classify()
        self.assertEqual(self.calls, [("localizer", self.localizer, "cpu"),
                                      ("classifier", self.model, "cpu", True)])
        self.assertEqual(service.localizer_state, LOCALIZER_CONNECTED)
        # A localized scratch keeps the rest of the print usable.
        self.assertTrue(prediction.damage_mask.any())
        self.assertFalse(prediction.exclusion_mask.all())
        self.assertEqual(localization_status(prediction.damage_type, prediction.damage_mask).state,
                         Availability.AVAILABLE)

    def test_missing_checkpoint_keeps_classifier_only(self):
        self.localizer.unlink()
        service, prediction = self.classify()
        self.assertEqual(self.calls, [("classifier", self.model, "cpu", False)])
        self.assertEqual(service.localizer_state, LOCALIZER_MISSING)
        self.assertTrue(prediction.exclusion_mask.all())

    def test_missing_loader_class_keeps_classifier_only(self):
        service, prediction = self.classify(loader=False)
        self.assertEqual(self.calls, [("classifier", self.model, "cpu", False)])
        self.assertEqual(service.localizer_state, LOCALIZER_UNSUPPORTED)
        self.assertTrue(prediction.exclusion_mask.all())

    def test_classifier_without_keyword_keeps_classifier_only(self):
        service, _ = self.classify(keyword=False)
        self.assertEqual(self.calls, [("classifier", self.model, "cpu", False)])
        self.assertEqual(service.localizer_state, LOCALIZER_UNSUPPORTED)

    def test_broken_localizer_never_blocks_classification(self):
        service, prediction = self.classify(loader_fails=True)
        self.assertEqual(self.calls, [("classifier", self.model, "cpu", False)])
        self.assertEqual(service.localizer_state, LOCALIZER_FAILED)
        self.assertTrue(prediction.exclusion_mask.all())

    def test_reload_resets_localizer_state(self):
        service, _ = self.classify()
        service.reload()
        self.assertEqual(service.localizer_state, LOCALIZER_NOT_LOADED)


if __name__ == "__main__":
    unittest.main()
