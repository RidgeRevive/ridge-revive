"""Real-source detail crops and integration-fed analysis; synthetic fixtures only."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, QRect, Qt, QThreadPool
from PySide6.QtGui import QImage
from PySide6.QtTest import QSignalSpy, QTest

from src.app.application import create_application
from src.app.main_window import MainWindow
from src.app.state import ModuleAvailability
from src.app.text import TEXT
from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
from src.integration import Availability, IntegrationPipeline
from src.quality.score import Comparison, QualityReport
from src.restoration import AdaptiveRestorer


class InspectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application([])

    def setUp(self):
        self.window = MainWindow(ModuleAvailability())
        self.window.clock.set_reduced(True)
        self.window.show()
        self.window.activateWindow()
        self.app.processEvents()
        self.page = self.window.command_center
        self.panel = self.page.viewport_panel
        self.viewport = self.panel.viewport
        self.inspector = self.page.inspector
        self.detail = self.inspector.detail_view
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)

    def tearDown(self):
        QThreadPool.globalInstance().waitForDone(5000)
        self.app.processEvents()
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.temp.cleanup()

    @staticmethod
    def pixels(image: QImage):
        gray = image.convertToFormat(QImage.Format.Format_Grayscale8)
        return np.frombuffer(gray.constBits(), np.uint8,
                             count=gray.height()*gray.bytesPerLine()).reshape(
                                 gray.height(), gray.bytesPerLine())[:, :gray.width()].copy()

    @staticmethod
    def source(shape=(96, 128)):
        return np.arange(shape[0]*shape[1], dtype=np.uint8).reshape(shape)

    @staticmethod
    def readonly(array):
        return np.frombuffer(array.tobytes(), array.dtype).reshape(array.shape)

    @staticmethod
    def bounds(widget):
        return QRect(widget.mapToGlobal(QPoint()), widget.size())

    def set_source(self, image):
        self.viewport.set_image(image)
        self.app.processEvents()

    def result(self, image=None, *, excluded=False):
        image = self.source() if image is None else image
        request = RestorationRequest(image, DamageType.CLEAN, Severity.NONE, None,
                                     np.full(image.shape, excluded, bool))
        result = IntegrationPipeline(AdaptiveRestorer()).run(request)
        return request, result

    def bind(self, image=None, *, excluded=False):
        request, result = self.result(image, excluded=excluded)
        self.set_source(request.image)
        self.page.set_integration_result(result, request=request)
        self.app.processEvents()
        return request, result

    def display_point(self, x, y):
        target = self.viewport.image_rect()
        height, width = self.viewport.original_image.shape
        return QPointF(target.left()+x*target.width()/width,
                       target.top()+y*target.height()/height)

    def assert_crop_matches_source(self):
        region = self.viewport.detail_region
        self.assertEqual(self.detail.region, region)
        self.assertFalse(region.isEmpty())
        self.assertTrue(QRect(0, 0, self.viewport.original_image.shape[1],
                             self.viewport.original_image.shape[0]).contains(region))
        expected = self.viewport.original_image[region.y():region.y()+region.height(),
                                                region.x():region.x()+region.width()]
        np.testing.assert_array_equal(self.pixels(self.detail.crop_image), expected)
        np.testing.assert_array_equal(self.detail.source_image, self.viewport.original_image)
        self.assertFalse(self.detail.source_image.flags.writeable)

    def load(self, path):
        finished = QSignalSpy(self.panel.load_finished)
        self.assertTrue(self.panel.load_image(path))
        for _ in range(300):
            if finished.count():
                break
            QTest.qWait(10)
        self.assertEqual(finished.count(), 1)
        return finished.at(0)[0]

    def test_empty_details_and_analysis_have_no_invented_values(self):
        self.assertTrue(self.viewport.detail_region.isEmpty())
        self.assertTrue(self.detail.crop_image.isNull())
        self.assertIsNone(self.detail.source_image)
        self.assertFalse(self.inspector.detail_center_button.isEnabled())
        self.assertEqual(self.inspector.dimensions.text(), "—")
        self.assertIsNone(self.page.integration_result)
        self.assertEqual(set(self.inspector.gauges),
                         {"quality_score", "matching_coverage", "analysis_coverage"})
        for gauge in self.inspector.gauges.values():
            self.assertIsNone(gauge.value)
            self.assertTrue(gauge.status_text)
        self.assertTrue(self.inspector.analysis_note.text())

    def test_detail_crop_uses_real_center_and_clamped_corner_pixels(self):
        image = self.source((73, 119))
        self.set_source(image)
        self.assertEqual(self.viewport.detail_region.size().toTuple(), (32, 32))
        self.assertTrue(self.viewport.detail_region.contains(QPoint(119//2, 73//2)))
        self.assert_crop_matches_source()
        selected = QSignalSpy(self.viewport.detail_selected)
        for x, y in ((.05, .05), (118.95, .05), (.05, 72.95), (118.95, 72.95)):
            with self.subTest(x=x, y=y):
                self.viewport.select_detail_at(self.display_point(x, y))
                self.app.processEvents()
                self.assertTrue(self.viewport.detail_region.contains(QPoint(int(x), int(y))))
                self.assert_crop_matches_source()
        self.assertGreater(selected.count(), 0)
        self.assertEqual(self.viewport.detail_region.bottomRight(), QPoint(118, 72))
        self.set_source(self.source((7, 11)))
        self.assertEqual(self.viewport.detail_region, QRect(0, 0, 11, 7))
        self.assert_crop_matches_source()

    def drag(self, start, end, button=Qt.MouseButton.LeftButton):
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtWidgets import QApplication
        none = Qt.MouseButton.NoButton
        for kind, point, held in ((QEvent.Type.MouseButtonPress, start, button),
                                  (QEvent.Type.MouseMove, (start+end)/2, button),
                                  (QEvent.Type.MouseMove, end, button),
                                  (QEvent.Type.MouseButtonRelease, end, none)):
            QApplication.sendEvent(self.viewport, QMouseEvent(
                kind, point, self.viewport.mapToGlobal(point), none if kind == QEvent.Type.MouseMove else button,
                held, Qt.KeyboardModifier.NoModifier))
        self.app.processEvents()

    def test_close_up_region_is_drawn_resized_and_moved_with_the_mouse(self):
        self.set_source(self.source((160, 240)))
        # Drag on the image: a new region from the press to the release point.
        self.drag(self.display_point(20.5, 30.5), self.display_point(80.5, 70.5))
        self.assertEqual(self.viewport.detail_region, QRect(20, 30, 61, 41))
        self.assert_crop_matches_source()
        # Drag the bottom-right corner: only that corner moves.
        frame = self.viewport.detail_display_rect()
        self.assertEqual(self.viewport.detail_handle_at(frame.bottomRight()), "br")
        self.drag(frame.bottomRight(), self.display_point(120.5, 100.5))
        self.assertEqual(self.viewport.detail_region, QRect(20, 30, 101, 71))
        # Edge midpoints are handles too.
        frame = self.viewport.detail_display_rect()
        left_mid = QPointF(frame.left(), frame.center().y())
        self.assertEqual(self.viewport.detail_handle_at(left_mid), "l")
        # Drag the inside: the region moves with the same size, kept inside the image.
        frame = self.viewport.detail_display_rect()
        self.assertEqual(self.viewport.detail_handle_at(frame.center()), "move")
        self.drag(frame.center(), frame.center() + QPointF(100000, 0))
        region = self.viewport.detail_region
        self.assertEqual(region.size().toTuple(), (101, 71))
        self.assertEqual(region.right(), 239)
        # A click centers the region on the clicked pixel and keeps the chosen size.
        QTest.mouseClick(self.viewport, Qt.MouseButton.LeftButton, pos=self.display_point(60.5, 80.5).toPoint())
        self.app.processEvents()
        self.assertEqual(self.viewport.detail_region.size().toTuple(), (101, 71))
        self.assertTrue(self.viewport.detail_region.contains(QPoint(60, 80)))
        # A tiny drag still gives a usable region.
        self.drag(self.display_point(5.2, 5.2), self.display_point(6.8, 6.8))
        self.assertGreaterEqual(min(self.viewport.detail_region.size().toTuple()), 4)
        self.assert_crop_matches_source()

    def test_right_button_pans_a_magnified_image_without_moving_the_region(self):
        self.set_source(self.source((160, 240)))
        self.viewport.set_zoom(3)
        self.app.processEvents()
        region = QRect(self.viewport.detail_region)
        before = self.viewport.source_point(self.viewport.view_rect().center())
        start = self.viewport.view_rect().center()
        self.drag(start, start + QPointF(-60, 0), Qt.MouseButton.RightButton)
        after = self.viewport.source_point(self.viewport.view_rect().center())
        self.assertGreater(after.x(), before.x())
        self.assertEqual(self.viewport.detail_region, region)

    def test_real_click_and_center_button_share_existing_source_mapping(self):
        self.set_source(self.source((160, 240)))
        point = self.display_point(58.5, 101.5).toPoint()
        mapped = self.viewport.source_point(QPointF(point))
        self.assertIsNotNone(mapped)
        selected = QSignalSpy(self.viewport.detail_selected)
        QTest.mouseClick(self.viewport, Qt.MouseButton.LeftButton, pos=point)
        self.app.processEvents()
        self.assertGreater(selected.count(), 0)
        self.assertTrue(self.viewport.detail_region.contains(QPoint(int(mapped.x()), int(mapped.y()))))
        self.assert_crop_matches_source()
        self.viewport.set_zoom(2)
        self.viewport.pan_by(QPointF(-35, 20))
        center_source = self.viewport.source_point(self.viewport.view_rect().center())
        self.assertIsNotNone(center_source)
        self.window.workspace_scroll.ensureWidgetVisible(self.inspector.detail_center_button)
        QTest.mouseClick(self.inspector.detail_center_button, Qt.MouseButton.LeftButton)
        self.app.processEvents()
        self.assertTrue(self.viewport.detail_region.contains(
            QPoint(int(center_source.x()), int(center_source.y()))))
        self.assert_crop_matches_source()

    def test_crop_and_source_roi_survive_zoom_pan_and_restored_comparison(self):
        original = self.source((180, 300))
        self.set_source(original)
        self.viewport.select_detail_at(self.display_point(188.5, 70.5))
        self.app.processEvents()
        region = QRect(self.viewport.detail_region)
        pixels = self.pixels(self.detail.crop_image)
        request = RestorationRequest(original, DamageType.NOISE, Severity.MILD, None,
                                     np.zeros(original.shape, bool))
        restored = RestorationResult(request, 255-original, np.zeros(original.shape, bool))
        self.viewport.set_restoration_result(restored, request=request)
        self.viewport.set_comparison(True)
        self.viewport.set_zoom(2)
        self.viewport.pan_by(QPointF(-90, 40))
        self.app.processEvents()
        self.assertEqual(self.viewport.detail_region, region)
        np.testing.assert_array_equal(self.pixels(self.detail.crop_image), pixels)
        self.assert_crop_matches_source()
        self.viewport.actual_size()
        self.viewport.fit_to_window()
        self.app.processEvents()
        self.assertEqual(self.viewport.detail_region, region)
        self.assert_crop_matches_source()

    def test_actual_pipeline_feeds_all_three_real_analysis_values(self):
        request, result = self.bind()
        self.assertIs(self.page.integration_result, result)
        self.assertIs(self.viewport.restoration_result, result.restoration)
        self.assertEqual(result.quality_status.state, Availability.AVAILABLE)
        expected = {"quality_score": result.quality.after.score,
                    "matching_coverage": 100*result.coverage,
                    "analysis_coverage": 100*result.analysis_coverage}
        for key, value in expected.items():
            self.assertIsNotNone(value)
            self.assertAlmostEqual(self.inspector.gauges[key].value, value)
            self.assertTrue(self.inspector.gauges[key].status_text)
        np.testing.assert_array_equal(self.viewport.original_image, request.image)
        self.assert_crop_matches_source()

    def test_known_zero_coverage_differs_from_pending_and_small_area_unscored(self):
        _, result = self.bind(excluded=True)
        self.assertEqual(result.coverage, 0)
        self.assertIsNone(self.inspector.gauges["quality_score"].value)
        self.assertEqual(self.inspector.gauges["matching_coverage"].value, 0)
        self.assertEqual(self.inspector.gauges["analysis_coverage"].value, 0)
        self.assertTrue(self.inspector.analysis_note.text())
        self.page.set_integration_result(None)
        for gauge in self.inspector.gauges.values():
            self.assertIsNone(gauge.value)
        _, small = self.bind(self.source((8, 8)))
        self.assertEqual(small.quality_status.state, Availability.UNAVAILABLE)
        self.assertIsNone(self.inspector.gauges["quality_score"].value)
        self.assertGreater(self.inspector.gauges["matching_coverage"].value, 0)
        self.assertAlmostEqual(self.inspector.gauges["analysis_coverage"].value,
                               small.analysis_coverage*100)

    def test_invalid_results_are_rejected_without_replacing_current_panels(self):
        request, result = self.bind()
        values = {key: gauge.value for key, gauge in self.inspector.gauges.items()}
        crop = self.pixels(self.detail.crop_image)
        other_request, foreign = self.result(self.source((97, 129)))
        same_request, _ = self.result(request.image)
        bad_shape = self.readonly(np.zeros((3, 4), bool))
        bad_type = self.readonly(result.eligibility_mask.astype(np.uint8))
        # Deliberately invalid input: a claimed score with no analysis support.
        empty_analysis = self.readonly(np.zeros(request.image.shape, bool))
        unsupported_report = QualityReport(coverage=0.0, score=10.0)
        unsupported = replace(result, analysis_mask=empty_analysis, analysis_coverage=0.0,
                              quality=Comparison(unsupported_report, unsupported_report))
        cases = ((object(), request), (result, None), (result, same_request),
                 (foreign, other_request), (replace(result, coverage=float("nan")), request),
                 (replace(result, analysis_coverage=1.1), request),
                 (replace(result, coverage=result.coverage/2), request),
                 (unsupported, request),
                 (replace(result, eligibility_mask=bad_shape), request),
                 (replace(result, analysis_mask=bad_type), request))
        for candidate, expected_request in cases:
            with self.subTest(candidate=type(candidate).__name__, request=expected_request is request):
                with self.assertRaises((TypeError, ValueError)):
                    self.page.set_integration_result(candidate, request=expected_request)
                self.assertIs(self.page.integration_result, result)
                self.assertIs(self.viewport.restoration_result, result.restoration)
                self.assertEqual({key: gauge.value for key, gauge in self.inspector.gauges.items()}, values)
                np.testing.assert_array_equal(self.pixels(self.detail.crop_image), crop)
        self.set_source(np.full(request.image.shape, 31, np.uint8))
        with self.assertRaises(ValueError):
            self.page.set_integration_result(result, request=request)
        self.assertIsNone(self.page.integration_result)

    def test_restoration_only_replacement_clears_analysis_but_keeps_real_crop(self):
        request, _ = self.bind()
        region = QRect(self.viewport.detail_region)
        crop = self.pixels(self.detail.crop_image)
        replacement = RestorationResult(request, request.image, request.exclusion_mask)
        self.viewport.set_restoration_result(replacement, request=request)
        self.app.processEvents()
        self.assertIsNone(self.page.integration_result)
        for gauge in self.inspector.gauges.values():
            self.assertIsNone(gauge.value)
        self.assertEqual(self.viewport.detail_region, region)
        np.testing.assert_array_equal(self.pixels(self.detail.crop_image), crop)

    def test_loading_failure_preserves_detail_and_result_then_reload_resets_them(self):
        _, result = self.bind()
        self.viewport.select_detail_at(self.display_point(19.5, 65.5))
        self.app.processEvents()
        original = self.viewport.original_image
        region = QRect(self.viewport.detail_region)
        crop = self.pixels(self.detail.crop_image)
        release = Event()

        def delayed_failure(path):
            release.wait(2)
            raise ValueError("synthetic load failure")

        finished = QSignalSpy(self.panel.load_finished)
        with patch("src.app.widgets.viewport.read_preview", side_effect=delayed_failure):
            try:
                self.assertTrue(self.panel.load_image(self.folder / "missing.png"))
                QTest.qWait(30)
                self.assertIs(self.viewport.original_image, original)
                self.assertIs(self.page.integration_result, result)
                self.assertEqual(self.viewport.detail_region, region)
                np.testing.assert_array_equal(self.pixels(self.detail.crop_image), crop)
            finally:
                release.set()
            for _ in range(200):
                if finished.count():
                    break
                QTest.qWait(10)
        self.assertEqual(finished.count(), 1)
        self.assertFalse(finished.at(0)[0])
        self.assertIs(self.page.integration_result, result)
        self.assertEqual(self.viewport.detail_region, region)
        np.testing.assert_array_equal(self.pixels(self.detail.crop_image), crop)
        self.assertNotEqual(self.inspector.source_note.text(), TEXT["image_loaded_note"])
        replacement = self.source((60, 80))
        success, encoded = cv2.imencode(".png", replacement)
        self.assertTrue(success)
        path = self.folder / "yeniden_sentetik.png"
        path.write_bytes(encoded.tobytes())
        self.assertTrue(self.load(path))
        self.assertIsNone(self.page.integration_result)
        self.assertEqual(self.inspector.dimensions.text(), "80 × 60 px")
        self.assertTrue(self.viewport.detail_region.contains(QPoint(40, 30)))
        self.assert_crop_matches_source()
        for gauge in self.inspector.gauges.values():
            self.assertIsNone(gauge.value)

    def test_detail_and_analysis_panels_stay_separate_and_reachable_when_narrow(self):
        self.set_source(self.source())
        for size in ((1440, 900), (900, 560)):
            with self.subTest(size=size):
                self.window.resize(*size)
                self.app.processEvents()
                self.assertFalse(self.bounds(self.inspector.source_panel).intersects(self.bounds(self.inspector)))
                self.assertFalse(self.bounds(self.panel).intersects(self.bounds(self.inspector.source_panel)))
                self.assertFalse(self.bounds(self.panel).intersects(self.bounds(self.inspector)))
                for widget in (self.detail, self.inspector.detail_center_button, *self.inspector.gauges.values()):
                    self.window.workspace_scroll.ensureWidgetVisible(widget)
                    self.app.processEvents()
                    self.assertTrue(widget.isVisible())
                    scroll_view = self.window.workspace_scroll.viewport()
                    self.assertTrue(scroll_view.rect().contains(widget.mapTo(scroll_view, widget.rect().center())))
                self.assertEqual(self.window.workspace_scroll.horizontalScrollBar().maximum(), 0)
                self.assert_crop_matches_source()


if __name__ == "__main__":
    unittest.main()
