"""Mask editing, the real restoration worker and PDF export in the workspace."""
import tempfile
import time
import unittest
from math import pi
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, Qt, QThreadPool
from PySide6.QtTest import QTest

from src.app.application import create_application
from src.app.main_window import MainWindow
from src.app.pages.command_center import _frozen
from src.app.state import ModuleAvailability
from src.app.text import SEVERITY_LABELS, TEXT
from src.app.widgets.mask_editor import DAMAGE, MaskEditorDialog
from src.common.contracts import DamageType, Severity
from src.integration import Availability, save_png


def finger(seed: int, size=(300, 260)) -> np.ndarray:
    """Loop-like ridges with phase singularities, which create real minutiae."""
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cx, cy = w*rng.uniform(.35, .65), h*rng.uniform(.35, .65)
    phase = (2*pi/rng.uniform(8, 10))*np.hypot((xx-cx)*rng.uniform(.8, 1.2), yy-cy)
    phase += 3*np.sin(.02*xx+rng.uniform(0, 6))*np.cos(.017*yy+rng.uniform(0, 6))
    for _ in range(18):
        mx, my = rng.uniform(20, w-20), rng.uniform(20, h-20)
        phase += rng.choice([-1, 1])*np.arctan2(yy-my, xx-mx)
    return np.clip(128+90*np.cos(phase), 0, 255).astype(np.uint8)


def impression(image: np.ndarray, seed: int, angle: float, shift, noise: float = 12) -> np.ndarray:
    """A second capture: rotated about the center, shifted, blurred and noisy."""
    rng = np.random.default_rng(1000+seed)
    h, w = image.shape
    matrix = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    matrix[:, 2] += shift
    out = cv2.warpAffine(image.astype(np.float32), matrix, (w, h), borderMode=cv2.BORDER_REFLECT)
    out = cv2.GaussianBlur(out, (3, 3), .8) + rng.normal(0, noise, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def ridges(seed: int = 0) -> np.ndarray:
    yy, xx = np.mgrid[-1:1:120j, -1:1:100j]
    noise = np.random.default_rng(seed).normal(0, 18, xx.shape)
    return np.clip(128+60*np.sin(xx*28+yy*6)+noise, 0, 255).astype(np.uint8)


class MaskEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application([])

    def test_dataset_mask_is_opt_in_and_does_not_verify_pixels(self):
        from PySide6.QtWidgets import QPushButton
        image = ridges()
        mask = np.zeros_like(image, dtype=np.uint8)
        mask[15:36, 20:52] = 255
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "images" / "sample.png"
            path = Path(folder) / "masks" / "sample__damage.png"
            path.parent.mkdir()
            path.write_bytes(cv2.imencode(".png", mask)[1].tobytes())
            dialog = MaskEditorDialog(image, np.ones(image.shape, bool), None,
                                      damage_needed=False, source_path=source)
            self.addCleanup(dialog.close)
            button = next(b for b in dialog.findChildren(QPushButton)
                          if b.text() == "Load dataset mask")
            self.assertIsNone(dialog.damage_mask)
            button.click()
            np.testing.assert_array_equal(dialog.damage_mask, mask != 0)
            self.assertTrue(dialog.exclusion_mask.all())
            path.write_bytes(b"bad")
            button.click()
            np.testing.assert_array_equal(dialog.damage_mask, mask != 0)

    def test_starts_from_the_current_masks_and_paints_only_what_the_user_marks(self):
        image = ridges()
        excluded = np.ones(image.shape, bool)
        dialog = MaskEditorDialog(image, excluded, None, damage_needed=False)
        try:
            self.assertTrue(dialog.exclusion_mask.all())
            self.assertIsNone(dialog.damage_mask)
            dialog.show()
            self.app.processEvents()
            canvas = dialog.canvas
            center = canvas.image_rect().center()
            QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=center.toPoint())
            verified = ~dialog.exclusion_mask
            self.assertTrue(verified.any())
            self.assertFalse(verified.all())
            canvas.tool = DAMAGE
            QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=(center+QPointF(10, 10)).toPoint())
            self.assertTrue(dialog.damage_mask.any())
            canvas.fill_verified(True)
            self.assertFalse(dialog.exclusion_mask.any())
            canvas.clear_damage()
            self.assertIsNone(dialog.damage_mask)
        finally:
            dialog.close()
            dialog.deleteLater()


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application([])

    def setUp(self):
        self.window = MainWindow(ModuleAvailability(restoration=Availability.AVAILABLE,
                                                    quality=Availability.AVAILABLE,
                                                    features=Availability.AVAILABLE,
                                                    matching=Availability.AVAILABLE))
        self.window.clock.set_reduced(True)
        self.window.show()
        self.app.processEvents()
        self.page = self.window.command_center
        self.viewport = self.page.viewport_panel.viewport
        self.controls = self.page.controls
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)

    def tearDown(self):
        QThreadPool.globalInstance().waitForDone(10000)
        self.app.processEvents()
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.temp.cleanup()

    def wait(self, condition, timeout=30.0):
        deadline = time.monotonic()+timeout
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.01)
        self.app.processEvents()
        return condition()

    def verify_everything(self, image):
        self.viewport.set_image(image)
        self.app.processEvents()
        self.controls.damage.setCurrentIndex(self.controls.damage.findData(DamageType.NOISE))
        self.app.processEvents()
        self.assertFalse(self.controls.restore_button.isEnabled())
        self.viewport.exclusion_mask = _frozen(np.zeros(image.shape, bool))
        self.controls.set_source(self.viewport.original_image, exclusion_mask=self.viewport.exclusion_mask)
        self.page._prepare_request()
        self.assertTrue(self.controls.restore_button.isEnabled())

    def test_prepared_blur_uses_paired_mask_and_reports_actual_method(self):
        from unittest.mock import patch
        from PySide6.QtWidgets import QPushButton, QDialog
        image = cv2.GaussianBlur(ridges(), (0, 0), 1.5)
        mask = np.zeros_like(image)
        mask[40:80, 30:70] = 255
        source = self.folder / "images" / "sample__blur__moderate.png"
        paired = self.folder / "masks" / "sample__blur__moderate__damage.png"
        for path, pixels in ((source, image), (paired, mask)):
            path.parent.mkdir()
            path.write_bytes(cv2.imencode(".png", pixels)[1].tobytes())
        self.assertTrue(self.page.viewport_panel.load_image(source))
        self.assertTrue(self.wait(lambda: self.viewport.image_loaded))

        def accept(dialog):
            buttons = {b.text(): b for b in dialog.findChildren(QPushButton)}
            buttons["Verify whole image"].click()
            buttons["Load dataset mask + Blur · Moderate"].click()
            return QDialog.DialogCode.Accepted

        with patch.object(MaskEditorDialog, "exec", accept):
            self.page.edit_mask()
        request = self.controls.prepared_request
        self.assertEqual(request.damage_type, DamageType.BLUR)
        self.assertEqual(request.severity, Severity.MODERATE)
        np.testing.assert_array_equal(request.damage_mask, mask != 0)
        self.controls.restore_button.click()
        self.assertTrue(self.wait(lambda: not self.page.restoration_running))
        self.assertIn("Local Gaussian deblur · 1,600", self.window.restoration_page.method.text())

    def test_export_waits_for_a_real_result(self):
        self.viewport.set_image(ridges())
        self.app.processEvents()
        self.assertFalse(self.page.viewport_panel.export_button.isEnabled())
        self.assertFalse(self.page.write_pdf(str(self.folder/"none.pdf"), "side_by_side"))
        self.assertFalse((self.folder/"none.pdf").exists())

    def test_restoration_runs_and_both_pdf_layouts_export(self):
        image = ridges()
        self.verify_everything(image)
        self.controls.restore_button.click()
        self.assertTrue(self.wait(lambda: not self.page.restoration_running))
        result = self.page.integration_result
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(result.restoration.request.image, image)
        self.assertIs(self.viewport.restoration_result, result.restoration)
        self.assertTrue(self.page.viewport_panel.export_button.isEnabled())
        self.assertTrue(self.page.viewport_panel.compare_button.isEnabled())
        # The quality page shows the same result, including both heatmaps.
        page = self.window.quality_page
        self.assertIs(page.result, result)
        self.assertIsNotNone(result.heatmaps)
        self.assertTrue(page.before_view.has_image and page.after_view.has_image)
        score_before, score_after, _ = page.cells["score"]
        self.assertEqual(score_before.text(), f"{result.quality.before.score:.1f}")
        self.assertEqual(score_after.text(), f"{result.quality.after.score:.1f}")
        # Denoising lowers Laplacian sharpness; the page explains that.
        dropped = (result.quality.after.sharpness < result.quality.before.sharpness
                   and result.quality.after.noise_sigma < result.quality.before.noise_sigma)
        self.assertEqual(page.sharpness_note.isVisibleTo(page), dropped)
        # Minutiae from the same run reach the page, on both images.
        comparison = self.page.features.comparison
        self.assertIsNotNone(comparison, self.page.features.message)
        self.assertEqual(page.before_minutiae.marker_count, len(comparison.before.detected))
        self.assertEqual(page.after_minutiae.marker_count, len(comparison.after.detected))
        self.assertGreater(page.after_minutiae.marker_count, 0)
        endings = sum(point.kind.value == "ending" for point in comparison.after.detected)
        self.assertEqual(page.feature_cells["endings"][1].text(), f"{endings:,}")
        self.assertEqual(page.feature_cells["descriptors"][0].text(),
                         f"{comparison.before.descriptor_count:,}")
        self.window.navigation.buttons["quality"].click()
        self.app.processEvents()
        self.assertTrue(page.content.isVisible())
        page.tabs["features_title"].click()
        self.app.processEvents()
        self.assertTrue(page.after_minutiae.isVisible())
        for layout in ("side_by_side", "restored_only"):
            path = self.folder/f"{layout}.pdf"
            self.assertTrue(self.page.write_pdf(str(path), layout))
            self.assertEqual(path.read_bytes()[:5], b"%PDF-")

    def test_finished_restoration_leads_step_by_step_to_the_next_sections(self):
        self.verify_everything(ridges())
        self.assertFalse(self.controls.results_button.isVisibleTo(self.controls))
        self.controls.restore_button.click()
        self.assertTrue(self.wait(lambda: not self.page.restoration_running))
        self.assertTrue(self.controls.results_button.isVisibleTo(self.controls))
        self.assertEqual(self.controls.note.text(), TEXT["guide_done"])
        self.controls.results_button.click()
        self.app.processEvents()
        self.assertIs(self.window.pages.currentWidget(), self.window.page_registry["restoration"])
        self.window.restoration_page.next_button.click()
        self.app.processEvents()
        self.assertIs(self.window.pages.currentWidget(), self.window.page_registry["quality"])
        self.window.quality_page.next_button.click()
        self.app.processEvents()
        self.assertIs(self.window.pages.currentWidget(), self.window.page_registry["matching"])
        # A new image clears the result and hides the shortcut again.
        self.viewport.set_image(ridges(seed=1))
        self.app.processEvents()
        self.assertFalse(self.controls.results_button.isVisibleTo(self.controls))

    def test_result_for_a_replaced_source_is_discarded(self):
        self.verify_everything(ridges())
        self.controls.restore_button.click()
        self.viewport.set_image(ridges(seed=1))
        self.assertTrue(self.wait(lambda: not self.page.restoration_running))
        self.assertIsNone(self.page.integration_result)
        self.assertIsNone(self.viewport.restoration_result)
        self.assertIsNone(self.window.quality_page.result)
        self.assertIsNone(self.page.features)
        self.assertEqual(self.window.quality_page.before_minutiae.marker_count, 0)

    def test_restoration_page_reports_exactly_what_changed(self):
        image = ridges()
        self.verify_everything(image)
        self.controls.restore_button.click()
        self.assertTrue(self.wait(lambda: not self.page.restoration_running))
        restoration = self.page.integration_result.restoration
        page = self.window.restoration_page
        self.assertIs(page.result, self.page.integration_result)
        self.window.navigation.buttons["restoration"].click()
        self.app.processEvents()
        self.assertTrue(page.content.isVisible())
        difference = np.abs(restoration.restored.astype(int) - image.astype(int))
        changed = int(np.count_nonzero(difference))
        added = int(np.count_nonzero(restoration.exclusion_mask & ~restoration.request.exclusion_mask))
        self.assertGreater(changed, 0)
        self.assertEqual(page.summary.changed, changed)
        self.assertEqual(page.summary.max_change, int(difference.max()))
        self.assertAlmostEqual(page.summary.mean_change, difference[difference > 0].mean())
        self.assertEqual(page.summary.added_exclusions, added)
        self.assertEqual(page.summary.verified_after,
                         int(np.count_nonzero(~restoration.exclusion_mask)))
        self.assertTrue(page.values["changed"].text().startswith(f"{changed:,} ("))
        self.assertEqual(page.method.text(), TEXT["restoration_method_noise"])
        from src.app.pages.restoration_page import difference_overlay, exclusions_overlay
        overlay = difference_overlay(restoration)
        self.assertTrue((overlay[difference == 0] == 0).all())
        self.assertTrue((overlay[difference > 0].sum(axis=1) > 0).any())
        np.testing.assert_array_equal(exclusions_overlay(restoration)[~restoration.exclusion_mask],
                                      np.repeat(image[~restoration.exclusion_mask][:, None], 3, axis=1))
        page.tabs["restoration_tab_difference"].click()
        self.assertTrue(page.difference_view.isVisible())
        page.tabs["restoration_tab_slider"].click()
        self.assertTrue(page.slider_view.isVisible() and page.slider_view.has_images)
        self.assertEqual(page.legend.text(), TEXT["slider_help"])
        # A new source empties the page instead of showing an old result.
        self.viewport.set_image(ridges(seed=2))
        self.app.processEvents()
        self.assertIsNone(page.result)
        self.assertTrue(page.empty_card.isVisible())

    def test_scratch_without_edits_is_reported_as_unchanged(self):
        from src.app.pages.restoration_page import summarize
        from src.common.contracts import RestorationRequest, RestorationResult
        image = ridges()
        damage = np.zeros(image.shape, bool)
        damage[40:50, :] = True
        request = RestorationRequest(image, DamageType.SCRATCH, Severity.MILD, damage,
                                     np.zeros(image.shape, bool))
        summary = summarize(RestorationResult(request, image, np.zeros(image.shape, bool)))
        self.assertEqual(summary.changed, 0)
        self.assertIsNone(summary.mean_change)
        self.assertEqual(summary.excluded_by_request, int(damage.sum()))
        self.assertEqual(summary.verified_after, image.size - int(damage.sum()))

    def test_severe_blur_without_edits_says_ridges_are_unrecoverable(self):
        from src.app.pages.command_center import CommandCenter
        image = np.full((96, 96), 120, np.uint8)  # no ridge pattern left: nothing to sharpen
        self.viewport.set_image(image)
        self.app.processEvents()
        self.controls.damage.setCurrentIndex(self.controls.damage.findData(DamageType.BLUR))
        self.controls.severity.setCurrentIndex(self.controls.severity.findData(Severity.SEVERE))
        self.app.processEvents()
        self.viewport.exclusion_mask = _frozen(np.zeros(image.shape, bool))
        self.controls.set_source(self.viewport.original_image, exclusion_mask=self.viewport.exclusion_mask)
        self.page._prepare_request()
        self.controls.restore_button.click()
        self.assertTrue(self.wait(lambda: not self.page.restoration_running))
        page = self.window.restoration_page
        self.assertEqual(page.summary.changed, 0)
        self.assertEqual(page.method.text(), TEXT["restoration_method_blur_unrecoverable"])
        self.assertEqual(page.unchanged_note.text(), TEXT["restoration_unchanged_severe_blur"])
        self.assertEqual(CommandCenter._method_text(DamageType.BLUR, Severity.SEVERE), TEXT["method_blur_severe"])

    def test_engine_selector_switches_learned_restoration(self):
        import os
        from src.app.pages.command_center import CommandCenter
        from src.app.widgets.restoration_console import ENGINE_CLASSICAL, ENGINE_LEARNED
        from src.restoration.adaptive_restorer import LEARNED_ENV, learned_available, learned_enabled
        saved = os.environ.get(LEARNED_ENV)
        self.addCleanup(lambda: os.environ.__setitem__(LEARNED_ENV, saved) if saved is not None
                        else os.environ.pop(LEARNED_ENV, None))
        engine = self.controls.engine
        engine.setCurrentIndex(engine.findData(ENGINE_CLASSICAL))
        self.app.processEvents()
        self.assertFalse(learned_enabled())
        self.assertEqual(CommandCenter._method_text(DamageType.BLUR, Severity.MODERATE),
                         TEXT["method_with_severity"].format(method=TEXT["method_blur"],
                                                             severity=SEVERITY_LABELS["moderate"]))
        if not learned_available():
            self.skipTest("no learned checkpoint in models/")
        engine.setCurrentIndex(engine.findData(ENGINE_LEARNED))
        self.app.processEvents()
        self.assertTrue(learned_enabled())
        self.assertEqual(CommandCenter._method_text(DamageType.BLUR, Severity.MODERATE),
                         TEXT["method_with_severity"].format(method=TEXT["method_learned"],
                                                             severity=SEVERITY_LABELS["moderate"]))
        # Severe blur is never redrawn, whichever engine is chosen.
        self.assertEqual(CommandCenter._method_text(DamageType.BLUR, Severity.SEVERE), TEXT["method_blur_severe"])

    # Matching reuses the workspace result and a verified reference.
    def restore(self, image, severity=None):
        self.verify_everything(image)
        if severity is not None:
            self.controls.severity.setCurrentIndex(self.controls.severity.findData(severity))
            self.app.processEvents()
            self.page._prepare_request()
        self.controls.restore_button.click()
        self.assertTrue(self.wait(lambda: not self.page.restoration_running))
        self.assertIsNotNone(self.page.features.comparison)

    def test_matching_waits_for_a_result_and_a_verified_reference(self):
        matching = self.window.matching_page
        self.assertIn("matching", self.window.page_registry)
        self.assertFalse(matching.run_button.isEnabled())
        self.assertEqual(matching.status.text(), TEXT["matching_need_result"])
        self.restore(impression(finger(3), 3, 0, (5, 4), noise=40))
        self.assertEqual(matching.status.text(), TEXT["matching_need_reference"])
        path = self.folder/"reference.png"
        save_png(path, finger(3))
        self.assertTrue(matching.load_reference(str(path)))
        # A new reference is unverified until its area is marked.
        self.assertTrue(matching.reference_exclusion.all())
        self.assertFalse(matching.run_button.isEnabled())
        self.assertFalse(matching.start_match())
        self.assertFalse(matching.load_reference(str(self.folder/"missing.png")))

    def test_matching_reports_both_sides_and_retires_stale_results(self):
        matching = self.window.matching_page
        # A shifted, noisy capture of the same finger; the classical matcher
        # tolerates shifts, not rotations, between captures.
        self.restore(impression(finger(0), 0, 0, (5, 4), noise=40), Severity.MODERATE)
        self.assertEqual(self.page.integration_result.restoration.request.severity, Severity.MODERATE)
        matching.set_reference(finger(0))
        matching.set_reference_exclusion(np.zeros(finger(0).shape, bool))
        self.assertTrue(matching.run_button.isEnabled())
        self.assertTrue(matching.start_match())
        self.assertTrue(self.wait(lambda: not matching.running))
        outcome = matching.outcome
        self.assertIsNotNone(outcome)
        comparison = outcome.comparison
        after = comparison.after.match
        self.assertFalse(after.skipped)
        # Restoration turns a failed match into a real one for the true finger.
        self.assertGreater(after.similarity, comparison.before.match.similarity)
        self.assertGreaterEqual(len(after.pairs), 3)
        self.assertEqual(matching.cells["matched"][1].text(), f"{len(after.pairs):,}")
        self.assertEqual(matching.cells["score"][1].text(), f"{after.similarity:.1f}")
        self.assertEqual(matching.cells["detected"][1].text(), f"{comparison.after.detected_count:,}")
        self.assertEqual(matching.pair_view.pair_count, len(after.pairs))
        # The probe was moved (5, 4) px without rotation.
        self.assertAlmostEqual(float(matching.cells["rotation"][1].text().rstrip("°")), 0, delta=2)
        self.assertAlmostEqual(float(matching.cells["shift"][1].text().split()[0]), np.hypot(5, 4), delta=2)
        matching.side_buttons["before"].click()
        self.assertEqual(matching.pair_view.pair_count, len(comparison.before.match.pairs))
        self.window.navigation.buttons["matching"].click()
        self.app.processEvents()
        self.assertTrue(matching.results_card.isVisible())
        self.assertEqual(self.window.header.title.text(), TEXT["matching"])
        # Changing the reference mask retires the result instead of relabelling it.
        excluded = np.zeros(finger(0).shape, bool)
        excluded[:, :40] = True
        matching.set_reference_exclusion(excluded)
        self.assertIsNone(matching.outcome)
        self.assertEqual(matching.cells["matched"][1].text(), "—")
        # So does a new workspace source.
        self.assertTrue(matching.start_match())
        self.viewport.set_image(ridges(seed=4))
        self.app.processEvents()
        self.assertTrue(self.wait(lambda: QThreadPool.globalInstance().activeThreadCount() == 0))
        self.assertIsNone(matching.outcome)
        self.assertFalse(matching.running)
        self.assertEqual(matching.status.text(), TEXT["matching_need_result"])

    def test_skipped_comparison_is_never_shown_as_a_zero_score(self):
        matching = self.window.matching_page
        self.restore(impression(finger(0), 0, 0, (5, 4), noise=40), Severity.MODERATE)
        matching.set_reference(finger(0))
        matching.set_reference_exclusion(np.zeros(finger(0).shape, bool))
        self.assertTrue(matching.start_match())
        self.assertTrue(self.wait(lambda: not matching.running))
        # Deliver the same outcome with the restored side skipped (too few minutiae).
        from dataclasses import replace
        from src.matching import MatchResult
        outcome = matching.outcome
        after = replace(outcome.comparison.after, match=MatchResult(None, skip_reason="too few minutiae"))
        matching._finished(matching._generation, replace(outcome, comparison=replace(outcome.comparison, after=after)))
        self.assertTrue(matching.outcome.comparison.after.match.skipped)
        for key in ("matched", "score"):
            self.assertEqual(matching.cells[key][1].text(), "—")
        caption = matching.pair_view.captions[0]
        self.assertNotIn(TEXT["matching_pairs"], caption)
        self.assertIn(TEXT["matching_decision_insufficient"], caption)

    def test_view_minutiae_draws_the_shown_comparison_and_retires_with_it(self):
        from src.app.pages.matching_page import MinutiaeDialog
        matching = self.window.matching_page
        matching.show_dialogs = False
        self.assertFalse(matching.minutiae_button.isEnabled())
        self.assertFalse(matching.view_minutiae())
        self.restore(impression(finger(0), 0, 0, (5, 4), noise=40))
        matching.set_reference(finger(0))
        matching.set_reference_exclusion(np.zeros(finger(0).shape, bool))
        self.assertTrue(matching.start_match())
        self.assertTrue(self.wait(lambda: not matching.running))
        outcome = matching.outcome
        # The drawing uses the exact inputs that produced the shown scores.
        self.assertIs(outcome.probe, self.page.integration_result.restoration)
        self.assertTrue(matching.minutiae_button.isEnabled())
        self.assertTrue(matching.view_minutiae())
        self.assertFalse(matching.minutiae_button.isEnabled())
        self.assertTrue(self.wait(lambda: not matching.minutiae_running))
        rgb = matching.minutiae_image
        self.assertEqual((rgb.dtype, rgb.ndim, rgb.shape[2]), (np.uint8, 3, 3))
        self.assertTrue(matching.minutiae_button.isEnabled())
        dialog = MinutiaeDialog(rgb, outcome.algorithm, matching)
        try:
            self.assertTrue(dialog.save(str(self.folder/"minutiae.png")))
            self.assertEqual(cv2.imread(str(self.folder/"minutiae.png")).shape, rgb.shape)
        finally:
            dialog.deleteLater()
        # A drawing in flight is discarded when the inputs change.
        self.assertTrue(matching.view_minutiae())
        excluded = np.zeros(finger(0).shape, bool)
        excluded[:, :40] = True
        matching.set_reference_exclusion(excluded)
        self.assertTrue(self.wait(lambda: QThreadPool.globalInstance().activeThreadCount() == 0))
        self.assertIsNone(matching.minutiae_image)
        self.assertFalse(matching.minutiae_running)
        self.assertFalse(matching.minutiae_button.isEnabled())

    def test_ml_matching_without_a_model_warns_instead_of_failing(self):
        from src.app.pages.matching_page import CLASSICAL, ML
        matching = self.window.matching_page
        matching.model_path = self.folder/"absent"/"logistic.json"
        self.restore(impression(finger(0), 0, 0, (5, 4), noise=40), Severity.MODERATE)
        matching.set_reference(finger(0))
        matching.set_reference_exclusion(np.zeros(finger(0).shape, bool))
        matching.set_algorithm(ML)
        self.assertEqual(matching.algorithm, ML)
        self.assertEqual(matching.status.text(), TEXT["matching_model_missing"])
        self.assertFalse(matching.start_match())
        self.assertFalse(matching.running)
        self.assertIsNone(matching.outcome)
        # A corrupt file is reported, not raised.
        matching.model_path = self.folder/"broken.json"
        matching.model_path.write_text("{", encoding="utf-8")
        self.assertFalse(matching.start_match())
        self.assertIn("JSONDecodeError", matching.status.text())
        # Classical matching keeps working.
        matching.set_algorithm(CLASSICAL)
        self.assertEqual(matching.status.text(), TEXT["matching_ready"])
        self.assertTrue(matching.start_match())
        self.assertTrue(self.wait(lambda: not matching.running))
        self.assertIsNone(matching.outcome.model)
        self.assertEqual(matching.cells["decision"][1].text(), "—")

    def test_ml_matching_scores_both_sides_and_shows_decisions(self):
        from src.app.pages.matching_page import ML
        from src.matching import MLMatcher
        matching = self.window.matching_page
        # A local stand-in for models/logistic.json: more overlap, higher score.
        matching.model_path = self.folder/"logistic.json"
        MLMatcher((8.0, 0.5, 0.0, 0.0, 0.0, 0.0), -2.0, 50.0).save(matching.model_path)
        self.restore(impression(finger(0), 0, 0, (5, 4), noise=40), Severity.MODERATE)
        matching.set_reference(finger(0))
        matching.set_reference_exclusion(np.zeros(finger(0).shape, bool))
        matching.set_algorithm(ML)
        self.assertTrue(matching.start_match())
        self.assertFalse(matching.algorithm_combo.isEnabled())
        self.assertTrue(self.wait(lambda: not matching.running))
        outcome = matching.outcome
        self.assertIsInstance(outcome.model, MLMatcher)
        comparison = outcome.comparison
        for col, stage in enumerate((comparison.before, comparison.after)):
            decision = outcome.model.accepts(stage.match)
            expected = ("matching_decision_insufficient" if decision is None
                        else "matching_decision_match" if decision else "matching_decision_no_match")
            self.assertEqual(matching.cells["decision"][col].text(), TEXT[expected])
            if stage.match.similarity is not None:
                self.assertEqual(matching.cells["score"][col].text(), f"{stage.match.similarity:.1f}")
        self.assertEqual(matching.note.text(), TEXT["matching_help_ml"])
        # Switching algorithm retires the ML result.
        matching.set_algorithm("classical")
        self.assertIsNone(matching.outcome)
        self.assertEqual(matching.cells["decision"][1].text(), "—")

    def test_quality_notes_point_to_the_matching_page(self):
        self.restore(ridges())
        notes = self.window.quality_page.notes.text()
        self.assertIn(TEXT["matching_quality_note"], notes)
        self.assertNotIn("no matcher is integrated", notes)




class MatchingImpostorTests(unittest.TestCase):
    def test_restored_print_still_rejects_another_finger(self):
        from src.app.pages.matching_page import reference_result
        from src.common.contracts import RestorationRequest
        from src.matching import compare_matching
        from src.restoration import AdaptiveRestorer
        probe = impression(finger(0), 0, 0, (5, 4), noise=40)
        request = RestorationRequest(probe, DamageType.NOISE, Severity.MODERATE, None, np.zeros(probe.shape, bool))
        restored = AdaptiveRestorer().restore(request)
        other = finger(11)
        comparison = compare_matching(restored, reference_result(other, np.zeros(other.shape, bool)))
        self.assertEqual(comparison.after.match.similarity, 0.0)
        # An unverified reference is skipped, never scored.
        skipped = compare_matching(restored, reference_result(other, np.ones(other.shape, bool)))
        self.assertTrue(skipped.after.match.skipped)
        self.assertIsNone(skipped.after.match.similarity)

    def test_ml_decision_text_covers_every_outcome(self):
        from src.app.pages.matching_page import ml_decision
        from src.matching import MLMatcher, MatchResult
        model = MLMatcher((0.0,)*6, 0.0, 50.0)
        skipped = MatchResult(None, (), None, skip_reason="unverified")
        self.assertEqual(ml_decision(model, skipped), "matching_decision_insufficient")
        self.assertEqual(ml_decision(model, MatchResult(60.0, (), None)), "matching_decision_match")
        self.assertEqual(ml_decision(model, MatchResult(40.0, (), None)), "matching_decision_no_match")
        scoring_only = MLMatcher((0.0,)*6, 0.0)
        self.assertEqual(ml_decision(scoring_only, MatchResult(40.0, (), None)), "matching_decision_no_threshold")


if __name__ == "__main__":
    unittest.main()
