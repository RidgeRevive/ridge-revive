"""Real Qt input checks for the overlay wheel; fixtures are synthetic gradients."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, QRect, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QSignalSpy, QTest

from src.app.application import create_application
from src.app.main_window import MainWindow
from src.app.state import ModuleAvailability
from src.app.theme import LAYOUT


class NavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application([])

    def setUp(self):
        self.window = MainWindow(ModuleAvailability())
        self.window.clock.set_reduced(True)
        self.window.show()
        self.window.activateWindow()
        self.app.processEvents()
        self.nav = self.window.navigation

    def tearDown(self):
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def open_menu(self):
        self.nav.set_expanded(True)
        self.app.processEvents()
        self.assertTrue(self.nav.is_expanded)

    def segment_point(self, button):
        """Find an interior pixel, avoiding antialiased sector boundaries."""
        path = button.segment_path
        bounds = path.boundingRect()
        candidates = [bounds.center()]
        candidates.extend(QPointF(bounds.left() + bounds.width()*x/10,
                                  bounds.top() + bounds.height()*y/10)
                          for x in range(1, 10) for y in range(1, 10))
        for candidate in candidates:
            point = candidate.toPoint()
            if all(path.contains(QPointF(point + QPoint(dx, dy)))
                   for dx, dy in ((0, 0), (-3, 0), (3, 0), (0, -3), (0, 3))):
                return point
        self.fail("No reachable interior pixel in " + button.key)

    def click_segment(self, key):
        button = self.nav.buttons[key]
        point = self.segment_point(button)
        self.assertIs(self.nav.childAt(button.mapTo(self.nav, point)), button)
        QTest.mouseClick(button, Qt.MouseButton.LeftButton, pos=point)
        self.app.processEvents()

    def test_segment_hit_regions_and_real_clicks_at_both_sizes(self):
        for size in ((1440, 900), (900, 560)):
            with self.subTest(size=size):
                self.window.resize(*size)
                self.window._select_page("workspace")
                self.app.processEvents()
                self.open_menu()
                for key in ("workspace", "settings", "about"):
                    button = self.nav.buttons[key]
                    inside = outside = 0
                    for x in range(2, button.width(), max(1, button.width()//12)):
                        for y in range(2, button.height(), max(1, button.height()//12)):
                            point = QPoint(x, y)
                            expected = button.segment_path.contains(QPointF(point))
                            self.assertEqual(button.hitButton(point), expected, (size, key, point))
                            inside += expected
                            outside += not expected
                    self.assertGreater(inside, 0)
                    self.assertGreater(outside, 0)
                self.click_segment("settings")
                self.assertIs(self.window.pages.currentWidget(), self.window.page_registry["settings"])
                self.assertFalse(self.nav.is_expanded)
                self.assertTrue(self.nav.hub.hasFocus())

    def test_scroll_keeps_rotation_and_full_cycle_restores_layout(self):
        self.open_menu()
        start = {key: button.geometry() for key, button in self.nav.buttons.items()}
        self.nav.rotate_steps(2)
        self.assertEqual(self.nav.rotation_degrees, 2*LAYOUT.navigation_step_degrees)
        self.assertNotEqual(start, {key: button.geometry() for key, button in self.nav.buttons.items()})
        self.nav.rotate_steps(4)
        self.app.processEvents()
        self.assertEqual(self.nav.rotation_degrees, 180)
        self.assertEqual(start, {key: button.geometry() for key, button in self.nav.buttons.items()})

    def test_real_mouse_wheel_over_section_rotates_ring(self):
        self.open_menu()
        button = self.nav.buttons["settings"]
        point = QPointF(self.segment_point(button))
        event = QWheelEvent(point, QPointF(button.mapToGlobal(point.toPoint())), QPoint(),
                            QPoint(0, -120), Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                            Qt.ScrollPhase.NoScrollPhase, False)
        QCoreApplication.sendEvent(button, event)
        self.app.processEvents()
        self.assertEqual(self.nav.rotation_degrees, LAYOUT.navigation_step_degrees)

    def test_locked_segments_cannot_navigate(self):
        self.open_menu()
        requested = QSignalSpy(self.nav.page_requested)
        for key in ("restoration", "quality", "matching"):
            button = self.nav.buttons[key]
            self.assertFalse(button.isEnabled())
            self.assertTrue(button.accessibleDescription())
            self.click_segment(key)
            self.assertEqual(requested.count(), 0)
            self.assertTrue(self.nav.is_expanded)
            self.assertTrue(self.nav.buttons["workspace"].isChecked())

    def test_tab_and_arrows_cycle_only_reachable_controls(self):
        self.open_menu()
        workspace, settings, about = (self.nav.buttons[key] for key in ("workspace", "settings", "about"))
        workspace.setFocus()
        for expected in (settings, about, workspace):
            QTest.keyClick(self.app.focusWidget(), Qt.Key.Key_Down)
            self.assertTrue(expected.hasFocus())
        QTest.keyClick(workspace, Qt.Key.Key_Up)
        self.assertTrue(about.hasFocus())
        self.nav.hub.setFocus()
        for expected in (workspace, settings, about, self.nav.hub):
            QTest.keyClick(self.app.focusWidget(), Qt.Key.Key_Tab)
            self.assertTrue(expected.hasFocus())
            self.assertTrue(self.nav.is_expanded)
        for expected in (about, settings, workspace, self.nav.hub):
            QTest.keyClick(self.app.focusWidget(), Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
            self.assertTrue(expected.hasFocus())
            self.assertTrue(self.nav.is_expanded)
        QTest.keyClick(self.nav.hub, Qt.Key.Key_Space)
        self.assertFalse(self.nav.is_expanded)
        self.open_menu()
        settings.setFocus()
        QTest.keyClick(settings, Qt.Key.Key_Return)
        self.assertIs(self.window.pages.currentWidget(), self.window.page_registry["settings"])
        self.assertFalse(self.nav.is_expanded)
        self.assertTrue(self.nav.hub.hasFocus())

    def test_escape_outside_click_and_selection_preserve_image_geometry(self):
        viewport = self.window.command_center.viewport_panel.viewport
        viewport.set_image(np.arange(320*480, dtype=np.uint8).reshape(320, 480))
        self.app.processEvents()
        original = viewport.original_image
        geometry = QRect(viewport.mapToGlobal(QPoint()), viewport.size())
        image_rect = viewport.image_rect()
        for action in ("escape", "outside", "selection"):
            with self.subTest(action=action):
                self.open_menu()
                self.assertEqual(QRect(viewport.mapToGlobal(QPoint()), viewport.size()), geometry)
                self.assertEqual(viewport.image_rect(), image_rect)
                if action == "escape":
                    QTest.keyClick(self.app.focusWidget(), Qt.Key.Key_Escape)
                elif action == "outside":
                    QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=viewport.rect().center())
                else:
                    self.click_segment("workspace")
                self.app.processEvents()
                self.assertFalse(self.nav.is_expanded)
                self.assertTrue(self.nav.hub.hasFocus())
                self.assertEqual(self.nav.width(), LAYOUT.compact_navigation_width)
                self.assertEqual(QRect(viewport.mapToGlobal(QPoint()), viewport.size()), geometry)
                self.assertEqual(viewport.image_rect(), image_rect)
                self.assertIs(viewport.original_image, original)

    def test_reversing_animation_leaves_closed_controls_unreachable(self):
        self.open_menu()
        settings = self.nav.buttons["settings"]
        point = self.segment_point(settings)
        self.window.clock.set_reduced(False)
        self.nav.set_expanded(False)
        # The closing surface is still visible, but must stop accepting input.
        QTest.mouseClick(settings, Qt.MouseButton.LeftButton, pos=point)
        self.assertIs(self.window.pages.currentWidget(), self.window.page_registry["workspace"])
        for _ in range(3):
            self.nav.set_expanded(True)
            QTest.qWait(20)
            self.nav.set_expanded(False)
            QTest.qWait(20)
        QTest.qWait(LAYOUT.navigation_transition_ms + 30)
        self.assertFalse(self.nav.is_expanded)
        self.assertEqual(self.nav.width(), LAYOUT.compact_navigation_width)
        self.assertTrue(self.nav.hub.hasFocus())
        for button in self.nav.buttons.values():
            self.assertFalse(button.isVisible())
            self.assertEqual(button.focusPolicy(), Qt.FocusPolicy.NoFocus)

    def test_reduced_motion_and_resize_finish_opening_with_focus(self):
        for interrupt in ("reduced", "resize"):
            with self.subTest(interrupt=interrupt):
                self.nav.set_expanded(False)
                self.window.resize(1440, 900)
                self.window.clock.set_reduced(False)
                self.app.processEvents()
                self.nav.set_expanded(True)
                QTest.qWait(35)
                if interrupt == "reduced":
                    self.window.clock.set_reduced(True)
                else:
                    self.window.resize(900, 560)
                self.app.processEvents()
                self.assertTrue(self.nav.is_expanded)
                self.assertTrue(self.nav.buttons["workspace"].hasFocus())
                self.assertEqual(self.nav.width(), LAYOUT.navigation_compact_expanded_width
                                 if interrupt == "resize" else LAYOUT.navigation_width)

    def test_escape_closes_menu_before_exiting_focus_mode(self):
        page = self.window.command_center
        page.set_focus_mode(True)
        self.app.processEvents()
        self.open_menu()
        QTest.keyClick(self.app.focusWidget(), Qt.Key.Key_Escape)
        self.app.processEvents()
        self.assertFalse(self.nav.is_expanded)
        self.assertTrue(page.focus_mode)
        self.assertTrue(self.nav.hub.hasFocus())
        QTest.keyClick(self.nav.hub, Qt.Key.Key_Escape)
        self.app.processEvents()
        self.assertFalse(page.focus_mode)


if __name__ == "__main__":
    unittest.main()
