"""Person 1 UI behavior tests. Fixtures are gradients, never biometric samples."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import subprocess
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, QRect, QThreadPool, Qt
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QApplication, QLabel

from src.app.application import create_application
from src.app.main_window import MainWindow
from src.app.state import ModuleAvailability, inspect_modules
from src.app.text import DAMAGE_LABELS, SEVERITY_LABELS, TEXT
from src.app.theme import COLORS, DEPTH, LAYOUT, apply_theme
from src.app.widgets.animated_logo import AnimatedLogo
from src.app.widgets.gauge import RadialGauge
from src.app.widgets.primitives import Card, action
from src.app.widgets.viewport import read_preview
from src.common.contracts import DamageType, Severity
from src.integration import Availability


class ApplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application([])

    def setUp(self):
        self.window = MainWindow(ModuleAvailability(restoration=Availability.AVAILABLE,
                                                    quality=Availability.AVAILABLE))
        self.window.show()
        self.app.processEvents()
        self.page = self.window.command_center
        self.panel = self.page.viewport_panel
        self.viewport = self.panel.viewport
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)

    def tearDown(self):
        QThreadPool.globalInstance().waitForDone(5000)
        self.app.processEvents()
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.temp.cleanup()

    def fixture(self, *, shape=(60, 120), suffix=".png"):
        image = np.arange(shape[0]*shape[1], dtype=np.uint8).reshape(shape)
        success, data = cv2.imencode(suffix, image)
        self.assertTrue(success)
        path = self.folder / ("sentetik_önizleme" + suffix)
        path.write_bytes(data.tobytes())
        return path, image

    def load(self, path):
        spy = QSignalSpy(self.panel.load_finished)
        self.assertTrue(self.panel.load_image(path))
        for _ in range(200):
            if spy.count():
                break
            QTest.qWait(10)
        self.assertEqual(spy.count(), 1, "Preview worker did not finish")
        return spy.at(0)[0]

    @staticmethod
    def screen_rect(widget):
        return QRect(widget.mapToGlobal(widget.rect().topLeft()), widget.size())

    def test_application_is_reused(self):
        self.assertIs(create_application([]), self.app)

    def test_import_does_not_create_application(self):
        result = subprocess.run([sys.executable, "-B", "-c",
                                 "import src.app; import src.app.main_window; "
                                 "from PySide6.QtWidgets import QApplication; "
                                 "assert QApplication.instance() is None"],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_window_title_is_turkish(self):
        self.assertEqual(self.window.windowTitle(), TEXT["app_title"])

    def test_expected_initial_size(self):
        self.assertEqual(self.window.width(), 1440)
        self.assertEqual(self.window.height(), 900)

    def test_approved_palette(self):
        expected = {"background": "#EDF1FF", "secondary": "#DDE8FE", "lavender": "#E9DEFF",
                    "navy": "#142D53", "accent": "#19C4E3", "blue": "#1B60D1", "violet": "#8A53DF",
                    "success": "#24C9A0", "panel": "#FFFFFF", "text": "#162949"}
        for key, value in expected.items():
            self.assertEqual(getattr(COLORS, key), value)

    def test_theme_can_be_reapplied(self):
        apply_theme(self.app)
        self.assertEqual(self.app.palette().window().color().name().upper(), COLORS.background)

    def test_header_and_menu_brand_share_clock_and_geometry(self):
        header_logo = self.window.header.brand_icon
        menu_logo = self.window.navigation.logo
        self.assertIsInstance(header_logo, AnimatedLogo)
        self.assertIs(header_logo.clock, self.window.clock)
        self.assertIs(menu_logo.clock, header_logo.clock)
        self.assertIs(header_logo.geometry, self.window.geometry_cache)
        self.assertIs(menu_logo.geometry, header_logo.geometry)
        self.assertIs(header_logo.parentWidget(), self.window.header.brand_emblem)
        self.assertGreaterEqual(header_logo.width(), 36)

    def test_background_fingerprints_use_shared_brand_and_visibility_tokens(self):
        background = self.window.background
        self.assertIs(background.clock, self.window.clock)
        self.assertIs(background.geometry, self.window.header.brand_icon.geometry)
        self.assertGreater(DEPTH.background_static_opacity, .075)
        self.assertGreater(DEPTH.background_fingerprint_opacity, DEPTH.background_static_opacity)
        self.assertLessEqual(DEPTH.background_fingerprint_opacity, 1)
        for reduced in (False, True):
            with self.subTest(reduced=reduced):
                self.window.clock.set_reduced(reduced)
                with patch.object(background.geometry, "paint") as paint:
                    background._render(2000)
                self.assertEqual(paint.call_count, background.motif_count())
                for call in paint.call_args_list:
                    self.assertEqual(call.kwargs["tint"], .35)
                    self.assertEqual(call.kwargs["fragment_time"], None if reduced else 2000)
                    self.assertFalse(call.kwargs["base"])
                    if reduced:
                        self.assertEqual(call.kwargs["opacity"], DEPTH.background_static_opacity)
                    else:
                        self.assertGreater(call.kwargs["opacity"], 0)
                        self.assertLessEqual(call.kwargs["opacity"], DEPTH.background_fingerprint_opacity)

    def test_primary_blue_violet_gradient_and_selected_text_keep_contrast(self):
        def luminance(ink):
            rgb = [int(ink[i:i+2], 16)/255 for i in (1, 3, 5)]
            linear = [value/12.92 if value <= .04045 else ((value+.055)/1.055)**2.4
                      for value in rgb]
            return sum(value*weight for value, weight in zip(linear, (.2126, .7152, .0722)))

        button = action(TEXT["restore_action"], primary=True)
        try:
            button.ensurePolished()
            palette = button.palette()
            gradient = palette.button().gradient()
            self.assertIsNotNone(gradient)
            stops = [ink.name().upper() for _, ink in gradient.stops()]
            self.assertIn(COLORS.blue, stops)
            self.assertIn(COLORS.violet, stops)
            self.assertEqual(palette.buttonText().color().name().upper(), COLORS.on_primary)
            pairs = [(COLORS.on_primary, stop) for stop in stops]
            pairs.extend((COLORS.blue, surface) for surface in
                         (COLORS.secondary, COLORS.hover_surface, COLORS.pressed))
            for foreground, background in pairs:
                with self.subTest(foreground=foreground, background=background):
                    dark, light = sorted((luminance(foreground), luminance(background)))
                    self.assertGreaterEqual((light+.05)/(dark+.05), 4.5)
        finally:
            button.deleteLater()

    def test_body_and_primary_action_contrast(self):
        def luminance(ink):
            rgb = [int(ink[i:i+2], 16)/255 for i in (1, 3, 5)]
            linear = [v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4 for v in rgb]
            return sum(v*w for v, w in zip(linear, (.2126, .7152, .0722)))
        pairs = [(COLORS.text, COLORS.panel), (COLORS.text_secondary, COLORS.background),
                 (COLORS.muted, COLORS.panel), (COLORS.on_primary, COLORS.blue)]
        button_palette = self.panel.load_button.palette()
        foreground = button_palette.buttonText().color().name()
        background = button_palette.button()
        gradient = background.gradient()
        if gradient is None:
            pairs.append((foreground, background.color().name()))
        else:
            self.assertGreater(len(gradient.stops()), 0)
            pairs.extend((foreground, stop.name()) for _, stop in gradient.stops())
        for foreground, background in pairs:
            light, dark = sorted((luminance(foreground), luminance(background)))
            self.assertGreaterEqual((dark+.05)/(light+.05), 4.5)

    def test_readable_installed_font(self):
        self.assertGreater(QFontMetrics(self.app.font()).horizontalAdvance("Image workspace"), 70)

    def test_only_available_destinations_enabled(self):
        self.assertEqual(set(self.window.page_registry),
                         {"workspace", "restoration", "quality", "about"})
        # Restoration and quality have working backends in this window; feature
        # extraction and the matcher are not supplied, so matching stays locked.
        for key, button in self.window.navigation.buttons.items():
            self.assertEqual(button.isEnabled(), key in self.window.page_registry)

    def test_sections_stay_locked_without_backends(self):
        window = MainWindow(ModuleAvailability())
        try:
            for key in ("restoration", "quality", "matching"):
                self.assertFalse(window.navigation.buttons[key].isEnabled())
        finally:
            window.close()
            window.deleteLater()

    def test_matching_needs_both_the_matcher_and_the_feature_extractor(self):
        for features in (Availability.UNAVAILABLE, Availability.AVAILABLE):
            window = MainWindow(ModuleAvailability(restoration=Availability.AVAILABLE,
                                                   quality=Availability.AVAILABLE, features=features,
                                                   matching=Availability.AVAILABLE))
            try:
                connected = features == Availability.AVAILABLE
                self.assertEqual(window.navigation.buttons["matching"].isEnabled(), connected)
                self.assertEqual("matching" in window.page_registry, connected)
            finally:
                window.close()
                window.deleteLater()

    def test_connected_sections_open_their_pages(self):
        self.window.navigation.buttons["about"].click()
        self.window.navigation.buttons["restoration"].click()
        self.app.processEvents()
        # Restoration is its own results page, not a second name for the workspace.
        self.assertIs(self.window.pages.currentWidget(), self.window.page_registry["restoration"])
        self.assertIsNot(self.window.page_registry["restoration"], self.window.workspace_scroll)
        self.assertEqual(self.window.header.title.text(), TEXT["restoration"])
        self.assertEqual(self.window.header.subtitle.text(), TEXT["restoration_subtitle"])
        page = self.window.restoration_page
        self.assertTrue(page.empty_card.isVisible())
        self.assertFalse(page.content.isVisible())
        # Its empty state leads to the restoration controls in the workspace.
        page.empty_button.click()
        self.app.processEvents()
        self.assertIs(self.window.pages.currentWidget(), self.window.workspace_scroll)
        self.assertIs(QApplication.focusWidget(), self.page.controls.damage)
        self.window.navigation.buttons["quality"].click()
        self.app.processEvents()
        self.assertIs(self.window.pages.currentWidget(), self.window.page_registry["quality"])
        self.assertEqual(self.window.header.title.text(), TEXT["quality"])
        # Without a result the page says so instead of showing empty metrics.
        self.assertTrue(self.window.quality_page.empty_card.isVisible())
        self.assertFalse(self.window.quality_page.content.isVisible())
        self.window.quality_page.empty_button.click()
        self.assertIs(self.window.pages.currentWidget(), self.window.workspace_scroll)

    def test_settings_section_is_removed(self):
        self.assertNotIn("settings", self.window.navigation.buttons)
        self.assertNotIn("settings", self.window.page_registry)

    def test_about_page_summarizes_the_project(self):
        self.window.navigation.buttons["about"].click()
        texts = {widget.text() for widget in self.window.page_registry["about"].findChildren(QLabel)}
        for key in ("about_intro", "about_capability_list", "about_approach_text"):
            self.assertIn(TEXT[key], texts)

    def test_navigation_to_about(self):
        self.window.navigation.buttons["about"].click()
        self.assertEqual(self.window.header.title.text(), TEXT["about"])

    def test_unavailable_navigation_stays_in_workspace(self):
        for key in ("matching",):
            self.window.navigation.buttons[key].click()
            self.assertIs(self.window.pages.currentWidget(), self.window.workspace_scroll)

    def test_unknown_page_has_no_effect(self):
        self.window._select_page("imaginary")
        self.assertIs(self.window.pages.currentWidget(), self.window.workspace_scroll)

    def test_empty_preview_has_no_pixels(self):
        self.assertFalse(self.viewport.image_loaded)
        self.assertTrue(self.viewport.display_image.isNull())
        self.assertIsNone(self.viewport.original_image)

    def test_empty_state_is_visible(self):
        self.assertTrue(self.viewport.empty_state.isVisible())
        self.assertEqual(self.viewport.empty_title.text(), TEXT["empty_title"])

    def test_load_action_is_enabled(self):
        self.assertTrue(self.panel.load_button.isEnabled())

    def test_empty_image_button_uses_header_action(self):
        from unittest.mock import patch
        with patch("src.app.widgets.viewport.QFileDialog.getOpenFileName", return_value=("", "")) as choose:
            self.panel.browse_button.click()
            choose.assert_called_once()

    def test_header_hosts_existing_load_action(self):
        button = self.panel.load_button
        actions = self.window.header.open_actions
        self.assertEqual(actions.count(), 1)
        self.assertIs(actions.itemAt(0).widget(), button)
        self.assertIs(button.parentWidget(), self.window.header)
        self.assertTrue(button.isVisible())
        self.assertEqual(self.viewport.empty_actions.indexOf(button), -1)
        self.assertEqual(self.panel.header.indexOf(button), -1)

    def test_header_has_no_idle_status_text(self):
        # The Ready badge and the empty viewer already say the app is waiting.
        header = self.window.header
        self.window.resize(1600, 900)
        self.app.processEvents()
        self.assertEqual(header.status.text(), "")
        self.assertFalse(header.status.isVisible())
        self.assertTrue(header.ready_badge.isVisible())
        path, _ = self.fixture()
        self.assertTrue(self.load(path))
        self.assertEqual(header.status.text(), TEXT["preview_ready"])

    def test_header_load_action_stays_hosted_after_success_and_failure(self):
        button = self.panel.load_button
        path, _ = self.fixture()
        for source, expected in ((path, True), (self.folder / "missing.png", False)):
            with self.subTest(success=expected):
                self.assertEqual(self.load(source), expected)
                self.assertIs(self.panel.load_button, button)
                self.assertIs(self.window.header.open_actions.itemAt(0).widget(), button)
                self.assertEqual(self.window.header.open_actions.count(), 1)
                self.assertIs(button.parentWidget(), self.window.header)
                self.assertTrue(button.isVisible())
                self.assertTrue(button.isEnabled())
                self.assertEqual(self.viewport.empty_actions.indexOf(button), -1)
                self.assertEqual(self.panel.header.indexOf(button), -1)

    def test_header_open_from_about_returns_to_workspace(self):
        self.window._select_page("about")
        self.window.navigation.set_expanded(True)
        with patch.object(self.panel, "choose_image") as choose_image:
            self.panel.load_button.click()
            choose_image.assert_called_once_with()
        self.assertIs(self.window.pages.currentWidget(), self.window.workspace_scroll)
        self.assertFalse(self.window.navigation.is_expanded)

    def test_valid_unicode_png_load_preserves_pixels(self):
        path, expected = self.fixture()
        self.assertTrue(self.load(path))
        np.testing.assert_array_equal(self.viewport.original_image, expected)
        self.assertEqual(self.viewport.display_image.size().toTuple(), (120, 60))

    def test_bmp_can_be_loaded(self):
        path, expected = self.fixture(suffix=".bmp")
        self.assertTrue(self.load(path))
        np.testing.assert_array_equal(self.viewport.original_image, expected)

    def test_jpeg_can_be_loaded(self):
        path, _ = self.fixture(suffix=".jpg")
        self.assertTrue(self.load(path))

    def test_loaded_preview_hides_empty_state(self):
        path, _ = self.fixture()
        self.load(path)
        self.assertFalse(self.viewport.empty_state.isVisible())

    def test_snapshot_cannot_be_modified(self):
        path, _ = self.fixture()
        self.load(path)
        with self.assertRaises(ValueError):
            self.viewport.original_image.setflags(write=True)

    def test_no_region_is_implicitly_verified(self):
        path, expected = self.fixture()
        self.load(path)
        self.assertEqual(self.viewport.exclusion_mask.shape, expected.shape)
        self.assertTrue(self.viewport.exclusion_mask.all())
        self.assertFalse(self.viewport.exclusion_mask.flags.writeable)

    def test_loading_does_not_change_metrics(self):
        path, _ = self.fixture()
        self.load(path)
        self.assertTrue(all(gauge.value is None for gauge in self.page.inspector.gauges.values()))

    def test_original_file_remains_unchanged(self):
        path, _ = self.fixture()
        before = path.read_bytes()
        self.load(path)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(len(list(self.folder.iterdir())), 1)

    def test_missing_file_reports_failure(self):
        self.assertFalse(self.load(self.folder / "missing.png"))
        self.assertFalse(self.viewport.image_loaded)

    def test_corrupt_file_reports_failure(self):
        path = self.folder / "broken.png"
        path.write_bytes(b"not an image")
        self.assertFalse(self.load(path))
        self.assertIn(TEXT["load_failed"], self.panel.message.text())

    def test_zero_length_file_rejected(self):
        path = self.folder / "empty.png"
        path.touch()
        self.assertFalse(self.load(path))

    def test_invalid_load_preserves_previous_preview(self):
        path, expected = self.fixture()
        self.load(path)
        self.assertFalse(self.load(self.folder / "missing.png"))
        np.testing.assert_array_equal(self.viewport.original_image, expected)

    def test_failure_message_does_not_disclose_path(self):
        self.load(self.folder / "private_filename.png")
        self.assertNotIn(str(self.folder), self.page.activity_message.text())
        self.assertNotIn("private_filename", self.page.activity_message.text())

    def test_file_size_preflight_prevents_decode(self):
        path, _ = self.fixture()
        with patch("src.app.widgets.viewport.MAX_FILE_BYTES", 1), patch("src.app.widgets.viewport.load_grayscale") as decode:
            with self.assertRaises(ValueError):
                read_preview(path)
            decode.assert_not_called()

    def test_pixel_budget_preflight_prevents_decode(self):
        path, _ = self.fixture()
        with patch("src.app.widgets.viewport.MAX_PIXELS", 10), patch("src.app.widgets.viewport.load_grayscale") as decode:
            with self.assertRaises(ValueError):
                read_preview(path)
            decode.assert_not_called()

    def test_side_budget_preflight_prevents_decode(self):
        path, _ = self.fixture()
        with patch("src.app.widgets.viewport.MAX_SIDE", 10), patch("src.app.widgets.viewport.load_grayscale") as decode:
            with self.assertRaises(ValueError):
                read_preview(path)
            decode.assert_not_called()

    def test_decode_dimension_disagreement_rejected(self):
        path, _ = self.fixture()
        with patch("src.app.widgets.viewport.load_grayscale", return_value=np.zeros((1, 2), np.uint8)):
            with self.assertRaises(ValueError):
                read_preview(path)

    def test_loading_uses_existing_integration_api(self):
        path, _ = self.fixture()
        from src.integration import load_grayscale
        with patch("src.app.widgets.viewport.load_grayscale", wraps=load_grayscale) as decode:
            self.assertTrue(self.load(path))
            decode.assert_called_once_with(path)

    def test_worker_does_not_block_event_loop(self):
        path, _ = self.fixture()
        from threading import Event
        release = Event()
        entered = Event()
        def delayed(source):
            entered.set()
            release.wait(3)
            return np.zeros((60, 120), np.uint8)
        with patch("src.app.widgets.viewport.load_grayscale", side_effect=delayed):
            self.panel.load_image(path)
            try:
                self.assertTrue(entered.wait(2))
                self.assertFalse(self.panel.load_button.isEnabled())
                self.assertFalse(self.panel.load_image(path))
                self.window.header.reduced_motion.setChecked(True)
                self.app.processEvents()
                self.assertTrue(self.window.clock.reduced)
            finally:
                release.set()
                QThreadPool.globalInstance().waitForDone(5000)
                self.app.processEvents()
        self.assertTrue(self.panel.load_button.isEnabled())

    def test_preview_aspect_ratio_is_exact(self):
        path, _ = self.fixture(shape=(31, 173))
        self.load(path)
        self.assertAlmostEqual(self.viewport.image_rect().width()/self.viewport.image_rect().height(), 173/31)

    def test_source_coordinates_map_to_original(self):
        path, _ = self.fixture()
        self.load(path)
        rect = self.viewport.image_rect()
        point = self.viewport.source_point(rect.center())
        self.assertAlmostEqual(point.x(), 60)
        self.assertAlmostEqual(point.y(), 30)
        self.assertIsNone(self.viewport.source_point(QPointF(0, 0)))
        self.assertIsNone(self.viewport.source_point(rect.bottomRight()))

    def test_empty_workspace_has_no_source_coordinates(self):
        self.assertIsNone(self.viewport.source_point(QPointF(40, 40)))

    def test_pixel_hover_reports_immutable_source_pixels(self):
        path, expected = self.fixture()
        self.assertTrue(self.load(path))
        self.app.processEvents()
        self.assertTrue(self.viewport.hasMouseTracking())
        position = self.viewport.image_rect().center().toPoint()
        source = self.viewport.source_point(QPointF(position))
        self.assertIsNotNone(source)
        x, y = int(source.x()), int(source.y())
        value = int(expected[y, x])
        spy = QSignalSpy(self.viewport.pixel_hovered)
        QTest.mouseMove(self.viewport, self.viewport.rect().topLeft())
        QTest.mouseMove(self.viewport, position)
        self.app.processEvents()
        self.assertGreater(spy.count(), 0)
        self.assertEqual(spy.at(spy.count()-1)[0], (x, y, value))
        self.assertEqual(self.panel.pixel_readout.text(), f"X {x} · Y {y} · Gray {value}")
        np.testing.assert_array_equal(self.viewport.original_image, expected)
        self.assertFalse(self.viewport.original_image.flags.writeable)

    def test_pixel_readout_clears_when_pointer_leaves(self):
        self.assertEqual(self.panel.pixel_readout.text(), TEXT["pixel_empty"])
        path, _ = self.fixture()
        self.assertTrue(self.load(path))
        self.app.processEvents()
        QTest.mouseMove(self.viewport, self.viewport.rect().topLeft())
        QTest.mouseMove(self.viewport, self.viewport.image_rect().center().toPoint())
        self.app.processEvents()
        self.assertNotEqual(self.panel.pixel_readout.text(), TEXT["pixel_empty"])
        spy = QSignalSpy(self.viewport.pixel_hovered)
        QCoreApplication.sendEvent(self.viewport, QEvent(QEvent.Type.Leave))
        self.app.processEvents()
        self.assertEqual(self.panel.pixel_readout.text(), TEXT["pixel_empty"])
        self.assertGreater(spy.count(), 0)
        self.assertIsNone(spy.at(spy.count()-1)[0])

    def test_resize_keeps_original_pixels(self):
        path, expected = self.fixture()
        self.load(path)
        for width, height in ((900, 560), (1366, 768), (1920, 1080)):
            self.window.resize(width, height)
            self.app.processEvents()
            np.testing.assert_array_equal(self.viewport.original_image, expected)

    def test_manual_damage_values_are_real_enums(self):
        combo = self.page.controls.damage
        self.assertEqual([combo.itemData(i) for i in range(combo.count())], list(DamageType))

    def test_clean_severity_is_none(self):
        self.assertEqual(self.page.controls.severity.currentData(), Severity.NONE)

    def test_damaged_severity_excludes_none(self):
        self.page.controls.damage.setCurrentIndex(1)
        combo = self.page.controls.severity
        self.assertEqual([combo.itemData(i) for i in range(combo.count())],
                         [Severity.MILD, Severity.MODERATE, Severity.SEVERE])

    def test_severity_returns_to_none_for_clean(self):
        self.page.controls.damage.setCurrentIndex(2)
        self.page.controls.severity.setCurrentIndex(2)
        self.page.controls.damage.setCurrentIndex(0)
        self.assertEqual(self.page.controls.severity.currentData(), Severity.NONE)

    def test_unimplemented_actions_are_disabled(self):
        self.assertFalse(self.page.controls.mask_button.isEnabled())
        self.assertFalse(self.page.controls.restore_button.isEnabled())

    def test_no_automatic_analysis_or_restoration(self):
        path, _ = self.fixture()
        with patch("src.integration.IntegrationPipeline.run") as run:
            self.load(path)
            self.page.controls.restore_button.click()
            run.assert_not_called()

    def test_metrics_initially_unavailable(self):
        self.assertEqual(len(self.page.inspector.gauges), 3)
        for gauge in self.page.inspector.gauges.values():
            self.assertIsNone(gauge.value)
            self.assertIn(TEXT["metric_unavailable"], gauge.accessibleDescription())
            self.assertIn(TEXT["analysis_pending"], gauge.accessibleDescription())

    def test_no_fake_reference_metrics(self):
        texts = " ".join(widget.text() for widget in self.window.findChildren(QLabel))
        self.assertNotIn("PSNR", texts)
        self.assertNotIn("SSIM", texts)
        self.assertNotIn("%", texts)

    def test_activity_changes_only_after_real_action(self):
        before = self.page.activity_message.text()
        QTest.qWait(60)
        self.assertEqual(self.page.activity_message.text(), before)
        path, _ = self.fixture()
        self.load(path)
        self.assertIn(TEXT["loaded"], self.page.activity_message.text())

    def test_navigation_preserves_loaded_image(self):
        path, expected = self.fixture()
        self.load(path)
        self.window._select_page("about")
        self.window._select_page("workspace")
        np.testing.assert_array_equal(self.viewport.original_image, expected)

    def test_reduced_motion_controls_synchronize(self):
        self.window.header.reduced_motion.setChecked(True)
        self.assertFalse(self.window.clock.timer.isActive())
        self.window.clock.set_reduced(False)
        self.assertFalse(self.window.header.reduced_motion.isChecked())
        self.assertTrue(self.window.clock.timer.isActive())

    def test_focus_mode_hides_support_panels(self):
        self.assertFalse(self.page.focus_mode)
        self.assertTrue(self.page.controls.isVisible())
        self.assertTrue(self.page.details_panel.isVisible())
        self.assertTrue(self.page.inspector.isVisible())
        self.assertFalse(self.panel.focus_button.isChecked())
        self.page.set_focus_mode(True)
        self.app.processEvents()
        self.assertTrue(self.page.focus_mode)
        # The console stays usable as a slim strip: controls, no gallery.
        self.assertTrue(self.page.controls.isVisible())
        self.assertTrue(self.page.controls.restore_button.isVisible())
        self.assertTrue(self.page.controls.mask_button.isVisible())
        self.assertTrue(self.page.controls.damage.isVisible())
        self.assertTrue(self.page.controls.summary.isVisible())
        self.assertFalse(self.page.controls.damage_group.isVisible())
        self.assertFalse(self.page.details_panel.isVisible())
        self.assertFalse(self.page.inspector.isVisible())
        self.assertTrue(self.panel.focus_button.isVisible())
        self.assertTrue(self.panel.focus_button.isChecked())

    def test_focus_button_restores_workspace_panels(self):
        path, _ = self.fixture()
        self.assertTrue(self.load(path))
        original = self.viewport.original_image
        self.page.set_focus_mode(True)
        self.app.processEvents()
        self.panel.focus_button.click()
        self.app.processEvents()
        self.assertFalse(self.page.focus_mode)
        self.assertTrue(self.page.controls.isVisible())
        self.assertTrue(self.page.details_panel.isVisible())
        self.assertTrue(self.page.inspector.isVisible())
        self.assertFalse(self.panel.focus_button.isChecked())
        self.assertIs(self.viewport.original_image, original)
        self.panel.focus_button.click()
        self.app.processEvents()
        self.assertTrue(self.page.focus_mode)
        self.assertFalse(self.page.details_panel.isVisible())
        self.assertTrue(self.panel.focus_button.isChecked())

    def test_small_window_has_reachable_controls(self):
        self.window.resize(900, 560)
        self.app.processEvents()
        self.assertEqual(self.window.navigation.width(), LAYOUT.compact_navigation_width)
        self.window.workspace_scroll.ensureWidgetVisible(self.page.controls.restore_button)
        self.app.processEvents()
        button = self.page.controls.restore_button
        position = button.mapTo(self.window.workspace_scroll.viewport(), button.rect().center())
        self.assertTrue(self.window.workspace_scroll.viewport().rect().contains(position))
        self.assertEqual(self.window.workspace_scroll.horizontalScrollBar().maximum(), 0)

    def test_desktop_layout_has_no_intersections(self):
        for size in ((1366, 768), (1600, 900), (1920, 1080)):
            self.window.resize(*size)
            self.app.processEvents()
            viewport = self.screen_rect(self.panel)
            self.assertFalse(viewport.intersects(self.screen_rect(self.page.inspector)))
            self.assertFalse(viewport.intersects(self.screen_rect(self.page.details_panel)))
            self.assertLessEqual(self.page.controls.geometry().right(), self.page.width())
            self.assertEqual(self.window.workspace_scroll.horizontalScrollBar().maximum(), 0)

    def test_support_panels_are_right_and_console_is_below(self):
        self.window.resize(1440, 900)
        self.app.processEvents()
        viewport = self.screen_rect(self.panel)
        details = self.screen_rect(self.page.details_panel)
        analysis = self.screen_rect(self.page.inspector)
        console = self.screen_rect(self.page.controls)
        # The viewer takes the full height on the left; the console and the
        # two panels (side by side, under the console) share the right column.
        for panel in (console, details, analysis):
            self.assertGreater(panel.left(), viewport.right())
        self.assertGreater(details.top(), console.bottom())
        self.assertGreater(analysis.top(), console.bottom())
        self.assertGreater(analysis.left(), details.right())
        self.assertGreater(viewport.height(), self.page.height()*.8)
        self.assertLessEqual(console.right(), self.screen_rect(self.page).right())

    def test_desktop_workspace_fits_without_vertical_scrolling(self):
        for size in ((1536, 793), (1600, 900), (1920, 1040)):
            with self.subTest(size=size):
                self.window.resize(*size)
                self.app.processEvents()
                self.assertEqual(self.window.workspace_scroll.verticalScrollBar().maximum(), 0)

    def test_narrow_layout_places_image_console_then_support_panels(self):
        for size in ((1100, 700), (900, 480)):
            with self.subTest(size=size):
                self.window.resize(*size)
                self.app.processEvents()
                image = self.screen_rect(self.panel)
                console = self.screen_rect(self.page.controls)
                details = self.screen_rect(self.page.details_panel)
                analysis = self.screen_rect(self.page.inspector)
                self.assertGreater(image.width(), self.page.width()*.9)
                self.assertGreater(console.top(), image.bottom())
                self.assertGreater(details.top(), console.bottom())
                self.assertGreater(analysis.top(), console.bottom())
                self.assertGreater(analysis.left(), details.right())
                for panel in (console, details, analysis):
                    self.assertFalse(image.intersects(panel))
                self.assertEqual(self.window.workspace_scroll.horizontalScrollBar().maximum(), 0)

    def test_responsive_reflow_preserves_source_mask_and_detail_region(self):
        path, expected = self.fixture(shape=(91, 173))
        self.assertTrue(self.load(path))
        original = self.viewport.original_image
        mask = self.viewport.exclusion_mask
        region = self.viewport.detail_region
        for size in ((900, 480), (1100, 700), (1366, 768), (1440, 900)):
            with self.subTest(size=size):
                self.window.resize(*size)
                self.app.processEvents()
                self.assertIs(self.viewport.original_image, original)
                self.assertIs(self.viewport.exclusion_mask, mask)
                self.assertEqual(self.viewport.detail_region, region)
                self.assertFalse(original.flags.writeable)
                self.assertFalse(mask.flags.writeable)
                self.assertTrue(mask.all())
                np.testing.assert_array_equal(original, expected)
                self.assertEqual(self.window.workspace_scroll.horizontalScrollBar().maximum(), 0)

    def test_keyboard_focus_reveals_compact_damage_gallery(self):
        self.window.resize(900, 480)
        self.window.activateWindow()
        self.app.processEvents()
        scroll = self.window.workspace_scroll
        scroll.verticalScrollBar().setValue(0)
        selected = self.page.controls.damage_buttons[DamageType.CLEAN]
        self.window.header.help_button.setFocus(Qt.FocusReason.TabFocusReason)
        self.app.processEvents()
        for _ in range(12):
            if selected.hasFocus():
                break
            QTest.keyClick(self.app.focusWidget(), Qt.Key.Key_Tab)
            self.app.processEvents()
        self.assertTrue(selected.hasFocus())
        self.assertGreater(scroll.verticalScrollBar().value(), 0)
        bounds = QRect(selected.mapTo(scroll.viewport(), selected.rect().topLeft()), selected.size())
        self.assertTrue(scroll.viewport().rect().contains(bounds))

    def test_resize_retains_focus_and_reveals_relocated_detail_control(self):
        self.window.resize(1440, 900)
        path, _ = self.fixture(shape=(91, 173))
        self.assertTrue(self.load(path))
        self.window.activateWindow()
        self.app.processEvents()
        button = self.page.inspector.detail_center_button
        button.setFocus(Qt.FocusReason.OtherFocusReason)
        self.app.processEvents()
        self.assertTrue(button.hasFocus())
        self.window.resize(900, 480)
        for _ in range(4):
            self.app.processEvents()
        self.assertIs(self.app.focusWidget(), button)
        self.assertTrue(button.hasFocus())
        scroll = self.window.workspace_scroll
        bounds = QRect(button.mapTo(scroll.viewport(), button.rect().topLeft()), button.size())
        self.assertTrue(scroll.viewport().rect().contains(bounds))

    def test_damage_gallery_uses_one_tab_stop_and_vertical_grid_navigation(self):
        self.window.resize(900, 700)
        self.window.activateWindow()
        controls = self.page.controls
        controls.damage.setCurrentIndex(1)
        self.app.processEvents()
        buttons = list(controls.damage_buttons.values())
        self.assertEqual(controls.damage.focusPolicy(), Qt.FocusPolicy.ClickFocus)
        for index, button in enumerate(buttons):
            expected = Qt.FocusPolicy.StrongFocus if index == 1 else Qt.FocusPolicy.ClickFocus
            self.assertEqual(button.focusPolicy(), expected)
        buttons[1].setFocus(Qt.FocusReason.TabFocusReason)
        QTest.keyClick(buttons[1], Qt.Key.Key_Down)
        self.app.processEvents()
        self.assertTrue(buttons[4].hasFocus())
        self.assertTrue(buttons[4].isChecked())
        self.assertEqual(controls.damage.currentData(), buttons[4].damage_type)
        QTest.keyClick(buttons[4], Qt.Key.Key_Up)
        self.app.processEvents()
        self.assertTrue(buttons[1].hasFocus())
        self.assertEqual(controls.damage.currentData(), buttons[1].damage_type)
        self.assertEqual(sum(button.focusPolicy() == Qt.FocusPolicy.StrongFocus for button in buttons), 1)
        QTest.keyClick(buttons[1], Qt.Key.Key_Tab)
        self.app.processEvents()
        self.assertTrue(controls.severity.hasFocus())

    def test_viewer_controls_expose_short_names_and_instruction_descriptions(self):
        actual_size = self.panel.actual_size_button
        self.assertEqual(actual_size.accessibleName(), TEXT["actual_size_short"])
        self.assertEqual(actual_size.accessibleDescription(), TEXT["actual_size"])
        self.assertEqual(actual_size.toolTip(), TEXT["actual_size"])
        compare = self.panel.compare_button
        self.assertEqual(compare.accessibleName(), TEXT["compare_short"])
        self.assertIn(TEXT["compare_help"], compare.accessibleDescription())
        self.assertIn(TEXT["result_pending"], compare.accessibleDescription())
        for button in (actual_size, compare, self.panel.fit_button, self.panel.focus_button):
            self.assertGreaterEqual(button.minimumWidth(), LAYOUT.tool_min_size)
            self.assertGreaterEqual(button.minimumHeight(), LAYOUT.tool_min_size)

    def test_minimum_height_keeps_controls_inside_scrollable_width(self):
        self.window.resize(900, 480)
        self.app.processEvents()
        self.assertEqual(self.window.minimumHeight(), 480)
        self.assertEqual(self.window.height(), 480)
        scroll = self.window.workspace_scroll
        self.assertEqual(scroll.horizontalScrollBar().maximum(), 0)
        restore = self.page.controls.restore_button
        scroll.ensureWidgetVisible(restore)
        self.app.processEvents()
        bounds = QRect(restore.mapTo(scroll.viewport(), restore.rect().topLeft()), restore.size())
        self.assertTrue(scroll.viewport().rect().contains(bounds))
        page_bounds = self.screen_rect(self.page)
        for widget in (self.panel, self.page.controls, self.page.details_panel, self.page.inspector):
            bounds = self.screen_rect(widget)
            self.assertGreaterEqual(bounds.left(), page_bounds.left())
            self.assertLessEqual(bounds.right(), page_bounds.right())

    def test_module_availability_is_truthful(self):
        modules = inspect_modules()
        self.assertEqual(modules.restoration, Availability.AVAILABLE)
        self.assertEqual(modules.quality, Availability.AVAILABLE)
        self.assertEqual(modules.classification, Availability.AVAILABLE)
        self.assertEqual(modules.features, Availability.AVAILABLE)
        self.assertEqual(modules.matching, Availability.AVAILABLE)

    def test_module_warning_is_visible(self):
        other = MainWindow(ModuleAvailability(diagnostics=("failure",)))
        self.assertEqual(other.header.status.text(), TEXT["module_warning"])
        other.close()
        other.deleteLater()

    def test_narrow_diagnostic_header_keeps_controls_reachable(self):
        other = MainWindow(ModuleAvailability(diagnostics=("failure",)))
        try:
            other.resize(900, 560)
            other.show()
            self.app.processEvents()
            header = other.header
            button = other.command_center.viewport_panel.load_button
            self.assertEqual(header.status.text(), TEXT["module_warning"])
            for widget in (header.status, button, header.reduced_motion):
                with self.subTest(widget=widget.accessibleName() or widget.text()):
                    self.assertTrue(widget.isVisible())
                    bounds = QRect(widget.mapTo(header, widget.rect().topLeft()), widget.size())
                    self.assertTrue(header.rect().contains(bounds))
            self.assertFalse(self.screen_rect(header.status).intersects(self.screen_rect(button)))
            self.assertFalse(self.screen_rect(button).intersects(self.screen_rect(header.reduced_motion)))
        finally:
            other.close()
            other.deleteLater()

    def test_localization_mappings_cover_shared_enums(self):
        self.assertEqual(set(DAMAGE_LABELS), {v.value for v in DamageType})
        self.assertEqual(set(SEVERITY_LABELS), {v.value for v in Severity})

    def test_scaling_150_percent_keeps_controls_reachable(self):
        code = """from src.app.application import create_application
from src.app.main_window import MainWindow
from src.app.state import ModuleAvailability
a=create_application([]); w=MainWindow(ModuleAvailability()); w.resize(900,560); w.show(); a.processEvents()
s=w.workspace_scroll; b=w.command_center.controls.restore_button; s.ensureWidgetVisible(b); a.processEvents()
assert s.viewport().rect().contains(b.mapTo(s.viewport(),b.rect().center()))
assert s.horizontalScrollBar().maximum()==0
w.close()
"""
        env = dict(os.environ, QT_SCALE_FACTOR="1.5")
        result = subprocess.run([sys.executable, "-B", "-c", code], env=env,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)


class CardMaterialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application([])

    def setUp(self):
        self.card = Card()
        self.card.resize(240, 160)
        self.card.show()
        self.app.processEvents()

    def tearDown(self):
        self.card.close()
        self.card.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_material_cache_is_reused_across_repaints(self):
        self.assertFalse(self.card._surface_cache.isNull())
        previous_key = self.card._surface_cache.cacheKey()
        with patch.object(self.card, "_render_surface", wraps=self.card._render_surface) as render:
            self.card.repaint()
            self.app.processEvents()
            self.card.repaint()
            render.assert_not_called()
        self.assertEqual(self.card._surface_cache.cacheKey(), previous_key)

    def test_material_cache_is_regenerated_after_resize(self):
        previous_key = self.card._surface_cache.cacheKey()
        with patch.object(self.card, "_render_surface", wraps=self.card._render_surface) as render:
            self.card.resize(280, 190)
            self.app.processEvents()
            self.card.repaint()
            render.assert_called_once_with()
        self.assertNotEqual(self.card._surface_cache.cacheKey(), previous_key)
        self.assertEqual(self.card._surface_cache_key[:2], (280, 190))


class GaugeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application([])

    def test_zero_is_real_value(self):
        gauge = RadialGauge()
        gauge.set_value(0)
        self.assertEqual(gauge.value, 0)
        self.assertNotEqual(gauge.accessibleDescription(), TEXT["metric_unavailable"])

    def test_none_restores_unavailable_state(self):
        gauge = RadialGauge()
        gauge.set_value(55)
        gauge.set_value(None)
        self.assertIsNone(gauge.value)

    def test_accessible_status_distinguishes_missing_value_and_real_zero(self):
        gauge = RadialGauge(TEXT["matching_coverage"], compact=True)
        gauge.unit = "%"
        gauge.set_status(TEXT["analysis_pending"])
        gauge.set_value(None)
        missing = gauge.accessibleDescription()
        self.assertIn(TEXT["metric_unavailable"], missing)
        self.assertIn(TEXT["analysis_pending"], missing)
        gauge.set_status(TEXT["analysis_empty"])
        gauge.set_value(0)
        self.assertEqual(gauge.value, 0)
        self.assertIn("0%", gauge.accessibleDescription())
        self.assertIn(TEXT["analysis_empty"], gauge.accessibleDescription())
        self.assertNotIn(TEXT["metric_unavailable"], gauge.accessibleDescription())
        gauge.set_status(TEXT["analysis_pending"])
        gauge.set_value(None)
        self.assertEqual(gauge.accessibleDescription(), missing)

    def test_invalid_values_preserve_previous_value(self):
        gauge = RadialGauge()
        gauge.set_value(20)
        for value in (-1, 101, float("nan"), float("inf"), True, "80"):
            with self.assertRaises((ValueError, TypeError)):
                gauge.set_value(value)
            self.assertEqual(gauge.value, 20)

    def test_invalid_bounds_rejected(self):
        for lo, hi in ((1, 1), (2, 1), (0, float("inf")), (True, 10)):
            with self.assertRaises((ValueError, TypeError)):
                RadialGauge(minimum=lo, maximum=hi)


if __name__ == "__main__":
    unittest.main()
