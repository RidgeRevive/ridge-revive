"""Qt viewport presentation and real-result gating; all pixels are synthetic."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, QRect, Qt, QThreadPool
from PySide6.QtTest import QSignalSpy, QTest

from src.app.application import create_application
from src.app.main_window import MainWindow
from src.app.state import ModuleAvailability
from src.app.widgets.primitives import Card
from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity


class ViewportPresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application([])

    def setUp(self):
        self.window = MainWindow(ModuleAvailability())
        self.window.clock.set_reduced(True)
        self.window.show()
        self.window.activateWindow()
        self.app.processEvents()
        self.panel = self.window.command_center.viewport_panel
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

    @staticmethod
    def bounds(widget):
        return QRect(widget.mapToGlobal(QPoint()), widget.size())

    def fixture_result(self, image=None):
        if image is None:
            image = np.full((180, 300), 40, np.uint8)
        request = RestorationRequest(image, DamageType.NOISE, Severity.MILD, None,
                                     np.zeros(image.shape, bool))
        # A contract object is the test double for a completed scientific stage.
        result = RestorationResult(request, np.full(image.shape, 200, np.uint8),
                                   np.zeros(image.shape, bool))
        return request, result

    def bind_result(self, image=None):
        request, result = self.fixture_result(image)
        self.viewport.set_image(request.image)
        self.viewport.set_restoration_result(result, request=request)
        self.app.processEvents()
        return request, result

    def load(self, path):
        spy = QSignalSpy(self.panel.load_finished)
        self.assertTrue(self.panel.load_image(path))
        for _ in range(200):
            if spy.count():
                break
            QTest.qWait(10)
        self.assertEqual(spy.count(), 1)
        return spy.at(0)[0]

    def test_empty_toolbar_and_pending_state_are_reachable_at_both_sizes(self):
        self.assertIsInstance(self.panel.toolbar_widget, Card)
        self.assertFalse(self.viewport.image_loaded)
        self.assertTrue(self.viewport.mask().isEmpty(), "The source surface must stay rectangular")
        for size in ((1440, 900), (900, 560)):
            with self.subTest(size=size):
                self.window.resize(*size)
                self.app.processEvents()
                self.assertTrue(self.panel.toolbar_widget.isVisible())
                self.assertEqual(self.panel.comparison_status.text(), "Waiting for restoration result")
                self.assertTrue(self.panel.comparison_status.isVisible())
                self.assertFalse(self.panel.compare_button.isEnabled())
                for button in (self.panel.zoom_out_button, self.panel.zoom_in_button,
                               self.panel.actual_size_button, self.panel.fit_button):
                    self.assertFalse(button.isEnabled())
                self.assertFalse(self.bounds(self.panel.toolbar_widget).intersects(self.bounds(self.viewport)))
                for button in (self.panel.zoom_out_button, self.panel.zoom_in_button,
                               self.panel.actual_size_button, self.panel.fit_button,
                               self.panel.compare_button, self.panel.focus_button):
                    self.window.workspace_scroll.ensureWidgetVisible(button)
                    self.app.processEvents()
                    self.assertTrue(button.isVisible())
                    self.assertTrue(self.panel.rect().contains(button.mapTo(self.panel, button.rect().center())))
                    scroll_view = self.window.workspace_scroll.viewport()
                    self.assertTrue(scroll_view.rect().contains(button.mapTo(scroll_view, button.rect().center())))
                self.assertEqual(self.window.workspace_scroll.horizontalScrollBar().maximum(), 0)

    def test_fit_keeps_every_source_corner_and_exact_aspect_ratio(self):
        for size in ((1440, 900), (900, 560)):
            self.window.resize(*size)
            for shape in ((720, 180), (180, 720), (31, 173)):
                with self.subTest(size=size, shape=shape):
                    image = np.arange(shape[0]*shape[1], dtype=np.uint8).reshape(shape)
                    self.viewport.set_image(image)
                    self.app.processEvents()
                    target, available = self.viewport.image_rect(), self.viewport.view_rect()
                    self.assertTrue(available.adjusted(-.001, -.001, .001, .001).contains(target))
                    self.assertAlmostEqual(target.width()/target.height(), shape[1]/shape[0])
                    for x, y in ((.1, .1), (shape[1]-.1, .1),
                                 (.1, shape[0]-.1), (shape[1]-.1, shape[0]-.1)):
                        point = QPointF(target.left()+x*target.width()/shape[1],
                                        target.top()+y*target.height()/shape[0])
                        mapped = self.viewport.source_point(point)
                        self.assertIsNotNone(mapped)
                        self.assertAlmostEqual(mapped.x(), x)
                        self.assertAlmostEqual(mapped.y(), y)
                    np.testing.assert_array_equal(self.viewport.original_image, image)
                    self.assertFalse(self.viewport.original_image.flags.writeable)
                    self.assertFalse(self.bounds(self.panel.toolbar_widget).intersects(self.bounds(self.viewport)))

    def test_toolbar_uses_existing_zoom_pan_actual_size_and_fit_transform(self):
        image = np.arange(720*1200, dtype=np.uint8).reshape(720, 1200)
        self.viewport.set_image(image)
        self.app.processEvents()
        QTest.mouseClick(self.panel.actual_size_button, Qt.MouseButton.LeftButton)
        self.assertAlmostEqual(self.viewport.zoom_factor, 1)
        self.assertAlmostEqual(self.viewport.image_rect().width()*self.viewport.devicePixelRatioF(), 1200)
        self.assertFalse(self.viewport.is_fit_mode)
        QTest.mouseClick(self.panel.zoom_in_button, Qt.MouseButton.LeftButton)
        self.assertAlmostEqual(self.viewport.zoom_factor, 1.25)
        self.viewport.pan_by(QPointF(-57, 31))
        target = self.viewport.image_rect()
        available = self.viewport.view_rect()
        for fraction in (.2, .5, .8):
            point = QPointF(available.left()+available.width()*fraction, available.center().y())
            source = self.viewport.source_point(point)
            self.assertIsNotNone(source)
            self.assertAlmostEqual(target.left()+source.x()*target.width()/1200, point.x())
            self.assertAlmostEqual(target.top()+source.y()*target.height()/720, point.y())
        self.viewport.pan_by(QPointF(100000, -100000))
        target = self.viewport.image_rect()
        if target.width() > available.width():
            self.assertLessEqual(target.left(), available.left()+.001)
            self.assertGreaterEqual(target.right(), available.right()-.001)
        QTest.mouseClick(self.panel.fit_button, Qt.MouseButton.LeftButton)
        self.assertTrue(self.viewport.is_fit_mode)
        self.assertTrue(available.adjusted(-.001, -.001, .001, .001).contains(self.viewport.image_rect()))
        np.testing.assert_array_equal(self.viewport.original_image, image)

    def test_compare_button_requires_a_real_result_and_preserves_view(self):
        self.viewport.set_comparison(True)
        self.assertFalse(self.viewport.comparison_active)
        request, result = self.fixture_result()
        self.viewport.set_image(request.image)
        self.app.processEvents()
        self.assertFalse(self.panel.compare_button.isEnabled())
        self.assertEqual(self.panel.comparison_status.text(), "Waiting for restoration result")
        self.viewport.set_restoration_result(result, request=request)
        self.app.processEvents()
        self.assertTrue(self.panel.compare_button.isEnabled())
        self.assertNotEqual(self.panel.comparison_status.text(), "Waiting for restoration result")
        before = self.viewport.image_rect()
        zoom = self.viewport.zoom_factor
        QTest.mouseClick(self.panel.compare_button, Qt.MouseButton.LeftButton)
        self.assertTrue(self.viewport.comparison_active)
        self.assertTrue(self.panel.compare_button.isChecked())
        self.assertEqual(self.viewport.image_rect(), before)
        self.assertEqual(self.viewport.zoom_factor, zoom)
        QTest.mouseClick(self.panel.compare_button, Qt.MouseButton.LeftButton)
        self.assertFalse(self.viewport.comparison_active)
        self.viewport.set_restoration_result(None)
        self.app.processEvents()
        self.assertFalse(self.panel.compare_button.isEnabled())
        self.assertIsNone(self.viewport.restoration_result)

    def test_comparison_renders_real_pixels_with_shared_coordinates(self):
        request, result = self.bind_result()
        before = self.viewport.image_rect()
        self.viewport.set_comparison(True)
        self.app.processEvents()
        self.assertIs(self.viewport.restoration_result, result)
        self.assertEqual(self.viewport.image_rect(), before)
        image = self.viewport.grab().toImage()
        ratio = image.devicePixelRatio()
        for fraction, value in ((.25, 40), (.75, 200)):
            point = QPointF(before.left()+before.width()*fraction, before.center().y())
            sample = image.pixelColor(round(point.x()*ratio), round(point.y()*ratio))
            self.assertEqual((sample.red(), sample.green(), sample.blue()), (value, value, value))
            source = self.viewport.source_point(point)
            self.assertAlmostEqual(source.x(), request.image.shape[1]*fraction)
        self.viewport.set_zoom(2)
        zoomed = self.viewport.image_rect()
        self.viewport.set_comparison(False)
        self.assertEqual(self.viewport.image_rect(), zoomed)
        self.viewport.set_comparison(True)
        point = self.viewport.view_rect().center()+QPointF(30, 0)
        QTest.mouseMove(self.viewport, self.viewport.rect().topLeft())
        QTest.mouseMove(self.viewport, point.toPoint())
        self.app.processEvents()
        mapped = self.viewport.source_point(QPointF(point.toPoint()))
        self.assertEqual(self.panel.pixel_readout.text(), f"X {int(mapped.x())} · Y {int(mapped.y())} · Gray 40")
        np.testing.assert_array_equal(self.viewport.original_image, request.image)

    def test_result_type_identity_and_source_rejection_are_transactional(self):
        request, result = self.bind_result()
        self.viewport.set_comparison(True)
        other_request, _ = self.fixture_result(request.image)
        foreign_request, foreign_result = self.fixture_result(np.full((181, 301), 13, np.uint8))
        cases = ((object(), request), (np.zeros((3, 3), np.uint8), request),
                 (result, None), (result, other_request), (foreign_result, foreign_request))
        for candidate, expected_request in cases:
            with self.subTest(candidate=type(candidate).__name__, request=expected_request is request):
                with self.assertRaises((TypeError, ValueError)):
                    self.viewport.set_restoration_result(candidate, request=expected_request)
                self.assertIs(self.viewport.restoration_result, result)
                self.assertTrue(self.viewport.comparison_active)
        self.viewport.set_image(np.full(request.image.shape, 80, np.uint8))
        with self.assertRaises(ValueError):
            self.viewport.set_restoration_result(result, request=request)
        self.assertIsNone(self.viewport.restoration_result)
        self.assertFalse(self.viewport.comparison_active)

    def test_failed_async_load_preserves_result_and_successful_load_resets_it(self):
        _, result = self.bind_result()
        self.viewport.set_comparison(True)
        self.viewport.set_zoom(1.5)
        zoom, fit_mode = self.viewport.zoom_factor, self.viewport.is_fit_mode
        original = self.viewport.original_image
        self.assertFalse(self.load(self.folder / "missing.png"))
        self.assertIs(self.viewport.original_image, original)
        self.assertIs(self.viewport.restoration_result, result)
        self.assertTrue(self.viewport.comparison_active)
        self.assertEqual(self.viewport.zoom_factor, zoom)
        self.assertEqual(self.viewport.is_fit_mode, fit_mode)
        # Error copy can resize the header; preserve view state rather than its
        # old screen position, and check the transform in the resized canvas.
        target = self.viewport.image_rect()
        point = self.viewport.view_rect().center()
        source = self.viewport.source_point(point)
        self.assertIsNotNone(source)
        height, width = original.shape
        self.assertAlmostEqual(target.left()+source.x()*target.width()/width, point.x())
        self.assertAlmostEqual(target.top()+source.y()*target.height()/height, point.y())
        replacement = np.arange(96*127, dtype=np.uint8).reshape(96, 127)
        success, encoded = cv2.imencode(".png", replacement)
        self.assertTrue(success)
        path = self.folder / "sentetik.png"
        path.write_bytes(encoded.tobytes())
        self.assertTrue(self.load(path))
        self.assertIsNone(self.viewport.restoration_result)
        self.assertFalse(self.viewport.comparison_active)
        self.assertFalse(self.panel.compare_button.isEnabled())
        self.assertEqual(self.panel.comparison_status.text(), "Waiting for restoration result")
        np.testing.assert_array_equal(self.viewport.original_image, replacement)

    def test_focus_mode_keeps_toolbar_reachable_and_manual_zoom_unchanged(self):
        self.bind_result(np.full((720, 1200), 40, np.uint8))
        self.viewport.set_zoom(2)
        self.viewport.set_comparison(True)
        self.window.command_center.set_focus_mode(True)
        self.app.processEvents()
        self.assertTrue(self.window.command_center.focus_mode)
        self.assertAlmostEqual(self.viewport.zoom_factor, 2)
        self.assertTrue(self.viewport.comparison_active)
        self.assertFalse(self.bounds(self.panel.toolbar_widget).intersects(self.bounds(self.viewport)))
        self.window.workspace_scroll.ensureWidgetVisible(self.panel.focus_button)
        QTest.mouseClick(self.panel.focus_button, Qt.MouseButton.LeftButton)
        self.app.processEvents()
        self.assertFalse(self.window.command_center.focus_mode)
        self.assertAlmostEqual(self.viewport.zoom_factor, 2)
        self.assertTrue(self.viewport.comparison_active)


if __name__ == "__main__":
    unittest.main()
