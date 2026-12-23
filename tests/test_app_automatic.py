"""Automatic / manual detection in the desktop workflow.

The trained classifier is replaced by a local stand-in that returns real
``DamagePrediction`` objects through ``DamageClassifierService``; fixtures are
synthetic pixels. No PyTorch install or model weights are needed.
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QThreadPool

from src.app.application import create_application
from src.app.main_window import MainWindow
from src.app.state import ModuleAvailability
from src.app.text import DAMAGE_LABELS, SEVERITY_LABELS, TEXT
from src.app.widgets.restoration_console import MODE_AUTOMATIC, MODE_MANUAL
from src.classification.prediction import DamagePrediction
from src.common.contracts import DamageType, Severity
from src.integration import Availability, ClassificationSource, DamageClassifierService


def ridges(seed: int = 0, offset: float = 128) -> np.ndarray:
    yy, xx = np.mgrid[-1:1:120j, -1:1:100j]
    noise = np.random.default_rng(seed).normal(0, 18, xx.shape)
    return np.clip(offset+60*np.sin(xx*28+yy*6)+noise, 0, 255).astype(np.uint8)


class StandIn:
    """Returns whatever ``make(image)`` builds; optionally waits for a gate first."""

    def __init__(self, make, gate: threading.Event | None = None):
        self.make, self.gate, self.calls = make, gate, 0

    def predict(self, image):
        self.calls += 1
        if self.gate is not None and self.calls == 1:
            self.gate.wait(10)
        return self.make(image)


def noise_prediction(image):
    return DamagePrediction.unlocalized(image.shape, DamageType.NOISE, Severity.MODERATE, .87)


class AutomaticWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.model = self.folder/"damage_classifier.pt"
        self.model.write_bytes(b"weights")
        self.window = None

    def tearDown(self):
        QThreadPool.globalInstance().waitForDone(10000)
        self.app.processEvents()
        if self.window is not None:
            self.window.close()
            self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.temp.cleanup()

    def open(self, make=noise_prediction, *, gate=None, factory=None, path=None):
        self.stand_ins = []

        def build(path, device):
            classifier = StandIn(make, gate)
            self.stand_ins.append(classifier)
            return classifier

        self.service = DamageClassifierService(self.model if path is None else path, factory=factory or build)
        modules = ModuleAvailability(restoration=Availability.AVAILABLE, quality=Availability.AVAILABLE,
                                     classification=Availability.AVAILABLE, features=Availability.AVAILABLE,
                                     matching=Availability.AVAILABLE)
        self.window = MainWindow(modules, classifier=self.service)
        self.window.clock.set_reduced(True)
        self.window.show()
        self.app.processEvents()
        self.page = self.window.command_center
        self.controls = self.page.controls
        self.viewport = self.page.viewport_panel.viewport

    def wait(self, condition, timeout=30.0):
        deadline = time.monotonic()+timeout
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.app.processEvents()
        return condition()

    def load(self, image):
        self.viewport.set_image(image)
        self.app.processEvents()
        self.assertTrue(self.wait(lambda: not self.page.classification_running))

    def verify_everything(self):
        self.page.apply_masks(np.zeros(self.viewport.original_image.shape, bool), None)
        self.page._prepare_request()

    def restore(self):
        self.assertTrue(self.controls.restore_button.isEnabled(), self.controls.note.text())
        self.controls.restore_button.click()
        self.assertTrue(self.wait(lambda: not self.page.restoration_running))
        self.assertIsNotNone(self.page.integration_result, self.page.activity_message.text())
        return self.page.integration_result

    def detection(self, key):
        return self.controls.detection_values[key].text()

    # -------------------------------------------------------------------------
    def test_automatic_classification_fills_labels_and_drives_restoration(self):
        self.open()
        self.assertEqual(self.controls.mode, MODE_AUTOMATIC)
        self.assertEqual(self.controls.model_status.text(), TEXT["model_ready"])
        # The model is created lazily in a worker, not at startup.
        self.assertFalse(self.service.loaded)
        self.load(ridges())
        prediction = self.page.prediction
        self.assertIsNotNone(prediction)
        self.assertEqual(self.controls.damage.currentData(), DamageType.NOISE)
        self.assertEqual(self.controls.severity.currentData(), Severity.MODERATE)
        self.assertEqual(self.detection("damage"), DAMAGE_LABELS["noise"])
        self.assertEqual(self.detection("severity"), SEVERITY_LABELS["moderate"])
        self.assertEqual(self.detection("confidence"), "87%")
        self.assertEqual(self.detection("localization"), TEXT["localization_unavailable"])
        self.assertEqual(self.detection("method"), TEXT["method_with_severity"].format(
            method=TEXT["method_noise"], severity=SEVERITY_LABELS["moderate"]))
        self.assertEqual(self.controls.detection_status.text(), TEXT["detection_ai"])
        self.assertFalse(self.controls.damage_group.isVisible())
        self.assertIn("87%", self.page.activity_message.text())
        # Unknown localization never verifies pixels: restoration waits for a mask.
        self.assertTrue(self.controls.prepared_request.exclusion_mask.all())
        self.assertFalse(self.controls.restore_button.isEnabled())
        self.verify_everything()
        self.assertEqual(self.page.prepared_source, ClassificationSource.AUTOMATIC)
        result = self.restore()
        self.assertEqual(result.classification_source, ClassificationSource.AUTOMATIC)
        self.assertIs(result.prediction, prediction)
        self.assertEqual(result.automatic_classification_status.state, Availability.AVAILABLE)
        self.assertIs(result.restoration.request, self.viewport.restoration_result.request)
        self.assertEqual(result.restoration.request.damage_type, DamageType.NOISE)
        self.assertEqual(result.matching_status.state, Availability.AVAILABLE)
        restoration_page = self.window.restoration_page
        self.assertTrue(restoration_page.labels_note.text().startswith("AI labels:"))
        self.assertEqual(restoration_page.method.text(), TEXT["restoration_method_noise"])
        self.assertIn("AI labels", self.window.quality_page.labels_note.text())
        matching = self.window.matching_page
        self.assertIsNone(matching.blocked_reason)
        self.assertIn("probe", matching.coverage.text())
        # A second image reuses the loaded model.
        self.load(ridges(seed=3))
        self.assertIsNotNone(self.page.prediction)
        self.assertEqual(self.service.load_count, 1)
        self.assertEqual(self.stand_ins[0].calls, 2)

    def test_missing_model_starts_in_manual_mode_with_a_clear_warning(self):
        self.open(path=self.folder/"absent.pt")
        self.assertEqual(self.controls.mode, MODE_MANUAL)
        self.assertEqual(self.controls.model_status.text(), TEXT["model_missing_short"])
        self.assertIn("No model connected", self.controls.model_status.text())
        self.assertIn("not found", self.controls.detection_status.text())
        self.assertTrue(self.controls.detection_status.isVisibleTo(self.controls))
        self.load(ridges())
        # Opening an image keeps the warning; it never turns into a prediction.
        self.assertIn("not found", self.controls.detection_status.text())
        self.assertIsNone(self.page.prediction)
        # Automatic Detection produces no prediction and no request.
        self.controls.mode_buttons[MODE_AUTOMATIC].click()
        self.app.processEvents()
        self.assertEqual(self.controls.mode, MODE_AUTOMATIC)
        self.assertIsNone(self.page.prediction)
        self.assertIsNone(self.controls.prepared_request)
        self.assertIn(TEXT["detection_switch_manual"], self.controls.detection_status.text())
        self.assertEqual(self.detection("damage"), "—")
        self.assertEqual(self.stand_ins, [])
        # Manual fallback.
        self.controls.mode_buttons[MODE_MANUAL].click()
        self.app.processEvents()
        self.controls.damage.setCurrentIndex(self.controls.damage.findData(DamageType.NOISE))
        self.verify_everything()
        self.assertEqual(self.page.prepared_source, ClassificationSource.MANUAL)
        result = self.restore()
        self.assertEqual(result.classification_source, ClassificationSource.MANUAL)
        self.assertIsNone(result.prediction)
        self.assertEqual(result.automatic_classification_status.state, Availability.UNAVAILABLE)

    def test_invalid_model_is_reported_and_manual_selection_still_works(self):
        def broken(path, device):
            raise RuntimeError("size mismatch for damage_head.weight")

        self.open(factory=broken)
        self.assertEqual(self.controls.mode, MODE_AUTOMATIC)
        self.load(ridges())
        self.assertIsNone(self.page.prediction)
        self.assertEqual(self.controls.model_status.text(), TEXT["model_failed_short"])
        self.assertIn("could not be loaded", self.controls.detection_status.text())
        self.assertIsNone(self.controls.prepared_request)
        self.assertFalse(self.controls.restore_button.isEnabled())
        self.controls.set_mode(MODE_MANUAL)
        self.app.processEvents()
        self.verify_everything()
        self.assertIsNotNone(self.controls.prepared_request)
        self.assertTrue(self.controls.restore_button.isEnabled())
        # The broken checkpoint is not re-read for the next image.
        self.controls.set_mode(MODE_AUTOMATIC)
        self.load(ridges(seed=2))
        self.assertEqual(self.service.load_count, 1)
        self.assertIn("could not be loaded", self.controls.detection_status.text())

    def test_manual_change_after_prediction_is_marked_as_user_changed(self):
        self.open()
        self.load(ridges())
        self.verify_everything()
        self.controls.damage.setCurrentIndex(self.controls.damage.findData(DamageType.BLUR))
        self.app.processEvents()
        self.assertTrue(self.page.prediction_overridden)
        self.assertEqual(self.page.prepared_source, ClassificationSource.MANUAL)
        expected = TEXT["detection_overridden"].format(damage=DAMAGE_LABELS["noise"],
                                                       severity=SEVERITY_LABELS["moderate"])
        self.assertEqual(self.controls.detection_status.text(), expected)
        self.assertEqual(self.detection("damage"), DAMAGE_LABELS["blur"])
        self.assertEqual(self.detection("method"), TEXT["method_with_severity"].format(
            method=TEXT["method_blur"], severity=SEVERITY_LABELS["moderate"]))
        result = self.restore()
        self.assertEqual(result.classification_source, ClassificationSource.MANUAL)
        self.assertEqual(result.restoration.request.damage_type, DamageType.BLUR)
        self.assertIsNotNone(result.prediction)
        self.assertIn("changed by the user", result.automatic_classification_status.message)
        self.assertIn("changed by user", self.window.restoration_page.labels_note.text())
        # Returning to the AI labels removes the user-changed state.
        self.controls.set_mode(MODE_MANUAL)
        self.controls.set_mode(MODE_AUTOMATIC)
        self.app.processEvents()
        self.assertFalse(self.page.prediction_overridden)
        self.assertEqual(self.controls.damage.currentData(), DamageType.NOISE)
        self.assertEqual(self.page.prepared_source, ClassificationSource.AUTOMATIC)

    def test_missing_localization_blocks_matching_and_damage_view(self):
        self.open(lambda image: DamagePrediction.unlocalized(image.shape, DamageType.SCRATCH,
                                                             Severity.SEVERE, .74))
        self.load(ridges())
        self.assertEqual(self.detection("localization"), TEXT["localization_blocks"])
        self.assertEqual(self.detection("method"), TEXT["method_none_exclude"])
        self.verify_everything()
        # The contract excludes everything, so nothing can be restored or matched.
        self.assertTrue(self.controls.prepared_request.exclusion_mask.all())
        self.assertFalse(self.controls.restore_button.isEnabled())

    def test_unpainted_damage_layer_keeps_the_ai_localization(self):
        def localized(image):
            damage = np.zeros(image.shape, bool)
            damage[50:56] = True
            return DamagePrediction(DamageType.BLUR, Severity.SEVERE, damage,
                                    np.zeros(image.shape, bool), .9)
        self.open(localized)
        self.load(ridges())
        # Apply mask from the editor with nothing painted red, before and after the AI.
        empty = np.zeros(self.viewport.original_image.shape, bool)
        self.page.apply_masks(empty, empty.copy())
        self.assertFalse(self.page.prediction_overridden)
        self.assertEqual(self.page.prepared_source, ClassificationSource.AUTOMATIC)
        self.assertTrue(self.controls.prepared_request.damage_mask[50:56].all())

    def test_needs_review_prediction_is_flagged_and_manual_selection_clears_it(self):
        self.open(lambda image: DamagePrediction.unlocalized(image.shape, DamageType.SCRATCH, Severity.MILD,
                                                             .55, needs_review=True))
        self.load(ridges())
        self.assertEqual(self.controls.detection_status.text(), TEXT["detection_needs_review"])
        self.assertEqual(self.detection("damage"), DAMAGE_LABELS[DamageType.SCRATCH.value])
        self.controls.set_mode(MODE_MANUAL)
        self.app.processEvents()
        self.assertNotEqual(self.controls.detection_status.text(), TEXT["detection_needs_review"])

    def test_class_probabilities_are_shown_most_probable_first(self):
        probabilities = ((DamageType.SCRATCH, .3), (DamageType.BLUR, .58), (DamageType.NOISE, .07),
                         (DamageType.CLEAN, .03), (DamageType.LOW_CONTRAST, .01),
                         (DamageType.PARTIAL_MISSING, .01))
        self.open(lambda image: DamagePrediction.unlocalized(image.shape, DamageType.BLUR, Severity.MILD, .58,
                                                             probabilities=probabilities))
        self.load(ridges())
        bars = self.controls.probability_bars
        self.assertTrue(bars.isVisible())
        self.assertEqual([name for name, _ in bars.items[:3]],
                         [DAMAGE_LABELS[v] for v in ("blur", "scratch", "noise")])
        self.assertAlmostEqual(bars.items[0][1], .58)
        self.assertIn("58%", bars.toolTip())
        # Manual Selection has no AI alternatives to show.
        self.controls.set_mode(MODE_MANUAL)
        self.app.processEvents()
        self.assertFalse(bars.isVisible())

    def test_prediction_without_probabilities_shows_no_bars(self):
        self.open(lambda image: DamagePrediction.unlocalized(image.shape, DamageType.BLUR, Severity.MILD, .9))
        self.load(ridges())
        self.assertFalse(self.controls.probability_bars.isVisible())

    def test_scratch_with_almost_no_localized_pixels_asks_for_a_check(self):
        def tiny(image):
            damage = np.zeros(image.shape, bool)
            damage[10, 10:30] = True  # 20 pixels
            return DamagePrediction(DamageType.SCRATCH, Severity.MODERATE, damage,
                                    np.zeros(image.shape, bool), .75)
        self.open(tiny)
        self.load(ridges())
        self.assertEqual(self.controls.detection_status.text(), TEXT["detection_tiny_localization"].format(
            damage=DAMAGE_LABELS["scratch"], damage_lower=DAMAGE_LABELS["scratch"].lower(), pixels=20,
            share=f"{20 / ridges().size:.1%}"))

    def test_tiny_localization_threshold_scales_with_image_area(self):
        from src.app.pages.command_center import _tiny_localization
        def prediction(shape, pixels):
            damage = np.zeros(shape, bool)
            damage.flat[:pixels] = True
            return DamagePrediction(DamageType.SCRATCH, Severity.MODERATE, damage, np.zeros(shape, bool), .8)
        self.assertTrue(_tiny_localization(prediction((103, 96), 49)))
        self.assertFalse(_tiny_localization(prediction((103, 96), 50)))
        # Four times larger in each direction: 16 times the area, so 447 pixels is still tiny.
        self.assertTrue(_tiny_localization(prediction((412, 384), 447)))
        self.assertFalse(_tiny_localization(prediction((412, 384), 800)))
        noise = DamagePrediction.unlocalized((103, 96), DamageType.NOISE, Severity.MILD, .8)
        self.assertFalse(_tiny_localization(noise))

    def test_scratch_with_a_real_localized_area_is_not_flagged(self):
        def real(image):
            damage = np.zeros(image.shape, bool)
            damage[40:50, :] = True
            return DamagePrediction(DamageType.SCRATCH, Severity.MODERATE, damage,
                                    np.zeros(image.shape, bool), .75)
        self.open(real)
        self.load(ridges())
        self.assertEqual(self.controls.detection_status.text(), TEXT["detection_ai"])

    def test_low_confidence_label_warns_but_stays_usable(self):
        self.open(lambda image: DamagePrediction.unlocalized(image.shape, DamageType.BLUR, Severity.MILD, .44))
        self.load(ridges())
        self.assertEqual(self.controls.detection_status.text(),
                         TEXT["detection_low_confidence"].format(confidence=.44))
        self.assertEqual(self.detection("damage"), DAMAGE_LABELS[DamageType.BLUR.value])

    def test_confident_label_shows_plain_ai_status(self):
        self.open(lambda image: DamagePrediction.unlocalized(image.shape, DamageType.BLUR, Severity.MILD, .5))
        self.load(ridges())
        self.assertEqual(self.controls.detection_status.text(), TEXT["detection_ai"])

    def test_localized_damage_is_shown_separately_from_exclusions(self):
        def localized(image):
            damage = np.zeros(image.shape, bool)
            damage[50:56, :] = True
            return DamagePrediction(DamageType.SCRATCH, Severity.MODERATE, damage,
                                    np.zeros(image.shape, bool), .66)

        self.open(localized)
        self.load(ridges())
        prediction = self.page.prediction
        self.assertEqual(self.detection("localization"), TEXT["localization_available"].format(pixels="600"))
        self.verify_everything()
        request = self.controls.prepared_request
        np.testing.assert_array_equal(request.damage_mask, prediction.damage_mask)
        self.assertTrue(request.exclusion_mask[50:56].all())
        self.assertFalse(request.exclusion_mask[:50].any())
        result = self.restore()
        self.assertEqual(result.localization_status.state, Availability.AVAILABLE)
        self.assertEqual(result.matching_status.state, Availability.AVAILABLE)
        page = self.window.restoration_page
        page.show_view("damage")
        self.assertTrue(page.damage_view.has_image)
        self.assertEqual(page.damage_view.caption, TEXT["restoration_damage_caption"])
        # With the visualization module the legend describes its damage heatmap.
        self.assertIn(page.legend.text(), (TEXT["restoration_legend_damage"],
                                           TEXT["restoration_legend_damage_heatmap"]))
        page.show_view("quality")
        self.assertIn("not AI damage detection", page.legend.text())
        for view in ("original", "exclusions", "restored", "compare", "difference"):
            page.show_view(view)
            self.assertEqual(page.current_view, view)
        self.assertTrue(page.original_view.has_image and page.restored_view.has_image)

    def test_matching_unavailable_reason_is_shown_for_an_unverifiable_result(self):
        self.open(lambda image: DamagePrediction.unlocalized(image.shape, DamageType.BLUR, Severity.MILD, .9))
        self.load(ridges())
        self.verify_everything()
        result = self.restore()
        self.assertEqual(result.matching_status.state, Availability.AVAILABLE)
        matching = self.window.matching_page
        matching.set_reference(ridges(seed=8))
        matching.set_reference_exclusion(np.zeros((120, 100), bool))
        self.assertTrue(matching.run_button.isEnabled())
        # Exclude every pixel through the mask editor's path: matching is blocked.
        self.page.apply_masks(np.ones((120, 100), bool), None)
        self.page._prepare_request()
        self.assertFalse(self.controls.restore_button.isEnabled())
        ready = self.page.integration_result
        from src.integration import IntegrationPipeline
        unverified = IntegrationPipeline().run(
            self.controls.prepared_request, classification_source=ClassificationSource.AUTOMATIC,
            prediction=self.page.prediction, matching=True)
        matching.set_result(unverified)
        self.assertIsNotNone(matching.blocked_reason)
        self.assertFalse(matching.run_button.isEnabled())
        self.assertIn("blocked", matching.status.text())
        self.assertFalse(matching.start_match())
        matching.set_result(ready)
        self.assertTrue(matching.run_button.isEnabled())

    def test_replaced_image_never_receives_the_previous_prediction(self):
        gate = threading.Event()

        def by_brightness(image):
            kind = DamageType.LOW_CONTRAST if image.mean() < 100 else DamageType.NOISE
            return DamagePrediction.unlocalized(image.shape, kind, Severity.MILD, .5)

        self.open(by_brightness, gate=gate)
        self.viewport.set_image(ridges(offset=128))   # first image: NOISE, held at the gate
        self.app.processEvents()
        self.assertTrue(self.page.classification_running)
        self.assertEqual(self.controls.detection_status.text(), TEXT["detection_running"])
        self.assertFalse(self.controls.restore_button.isEnabled())
        second = ridges(seed=5, offset=60)
        self.viewport.set_image(second)                # second image: LOW_CONTRAST
        self.app.processEvents()
        self.assertIsNone(self.page.prediction)
        gate.set()
        self.assertTrue(self.wait(lambda: self.page.prediction is not None
                                  and not self.page.classification_running))
        self.assertEqual(self.page.prediction.damage_type, DamageType.LOW_CONTRAST)
        self.assertEqual(self.controls.damage.currentData(), DamageType.LOW_CONTRAST)
        np.testing.assert_array_equal(self.controls.prepared_request.image, second)

    def test_new_image_clears_results_from_the_previous_image(self):
        self.open()
        self.load(ridges())
        self.verify_everything()
        self.restore()
        self.assertIsNotNone(self.window.restoration_page.result)
        self.viewport.set_image(ridges(seed=9))
        self.app.processEvents()
        self.assertIsNone(self.page.integration_result)
        self.assertIsNone(self.window.restoration_page.result)
        self.assertIsNone(self.window.matching_page._result)
        # The verification mask does not carry over either.
        self.assertTrue(self.viewport.exclusion_mask.all())
        self.assertTrue(self.wait(lambda: not self.page.classification_running))
        self.assertIsNotNone(self.page.prediction)

    def test_restoration_started_for_an_old_image_is_discarded(self):
        self.open()
        self.load(ridges())
        self.verify_everything()
        self.controls.restore_button.click()
        self.viewport.set_image(ridges(seed=4))
        self.assertTrue(self.wait(lambda: not self.page.restoration_running))
        self.assertIsNone(self.page.integration_result)
        self.assertIsNone(self.viewport.restoration_result)

    def test_classification_does_not_block_the_interface(self):
        gate = threading.Event()
        self.open(gate=gate)
        started = time.monotonic()
        self.viewport.set_image(ridges())
        self.app.processEvents()
        # The GUI thread returned while the classifier is still waiting.
        self.assertLess(time.monotonic()-started, 2.0)
        self.assertTrue(self.page.classification_running)
        self.assertTrue(self.controls.busy)
        self.assertEqual(self.page.activity_message.text(), TEXT["classification_running_activity"])
        gate.set()
        self.assertTrue(self.wait(lambda: not self.page.classification_running))
        self.assertFalse(self.controls.busy)

    def test_desktop_layout_fits_in_automatic_mode(self):
        self.open()
        self.load(ridges())
        for size in ((1536, 793), (1600, 900)):
            with self.subTest(size=size):
                self.window.resize(*size)
                self.app.processEvents()
                self.assertEqual(self.window.workspace_scroll.verticalScrollBar().maximum(), 0)

    def test_restoration_view_tabs_fit_without_horizontal_scrolling(self):
        self.open()
        self.load(ridges())
        self.verify_everything()
        self.restore()
        self.window.navigation.buttons["restoration"].click()
        page = self.window.page_registry["restoration"]
        for size in ((1280, 800), (1440, 900), (1920, 1080)):
            with self.subTest(size=size):
                self.window.resize(*size)
                self.app.processEvents()
                self.assertEqual(page.horizontalScrollBar().maximum(), 0)


if __name__ == "__main__":
    unittest.main()
