"""Elapsed-time animation, cached geometry, and resource lifecycle checks."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest
import shiboken6
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtTest import QSignalSpy, QTest
from src.app.application import create_application
from src.app.main_window import MainWindow
from src.app.motion import (
    LOGO_CYCLE_MS, LOGO_HOLD_END, LOGO_HOLD_START,
    background_frame, logo_completion, logo_frame, ridge_opacity,
)
from src.app.state import ModuleAvailability


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application([])

    def setUp(self):
        self.window = MainWindow(ModuleAvailability())

    def tearDown(self):
        if shiboken6.isValid(self.window):
            self.window.close()
            self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_logo_draws_then_holds(self):
        self.assertEqual(logo_frame(0).draw, 0)
        self.assertGreater(logo_frame(1800).draw, logo_frame(600).draw)
        self.assertEqual(logo_frame(3500).draw, 1)
        self.assertEqual(logo_frame(4200).fade, 0)

    def test_logo_selected_segments_fade(self):
        self.assertGreater(logo_frame(5800).fade, .9)

    def test_logo_loop_is_periodic(self):
        self.assertEqual(logo_frame(1300), logo_frame(7300))

    def test_logo_tint_transitions(self):
        self.assertNotEqual(logo_frame(1000).tint, logo_frame(3000).tint)

    def test_complete_emblem_is_opaque_for_every_fragment_during_hold(self):
        phases = (LOGO_HOLD_START, (LOGO_HOLD_START+LOGO_HOLD_END)/2, LOGO_HOLD_END)
        for cycle in (0, 1):
            for phase in phases:
                milliseconds = (cycle+phase)*LOGO_CYCLE_MS
                complete = logo_completion(milliseconds)
                with self.subTest(cycle=cycle, phase=phase):
                    self.assertEqual(complete, 1)
                    for ridge, fragments in enumerate(self.window.geometry_cache.fragments):
                        for segment in range(len(fragments)):
                            self.assertEqual(ridge_opacity(milliseconds, ridge, segment, complete), 1)

    def test_fragment_opacity_is_continuous_at_loop_boundary(self):
        epsilon = .001
        for ridge, fragments in enumerate(self.window.geometry_cache.fragments):
            for segment in range(len(fragments)):
                with self.subTest(ridge=ridge, segment=segment):
                    end = ridge_opacity(LOGO_CYCLE_MS-epsilon, ridge, segment,
                                        logo_completion(LOGO_CYCLE_MS-epsilon))
                    start = ridge_opacity(epsilon, ridge, segment, logo_completion(epsilon))
                    self.assertAlmostEqual(end, start, delta=.001)

    def test_fragment_timing_is_deterministic_and_varied(self):
        fragments = ((0, 0), (0, 1), (1, 0), (3, 2), (8, 4), (15, 1))
        times = range(0, int(LOGO_CYCLE_MS), 240)
        patterns = []
        for ridge, segment in fragments:
            pattern = tuple(ridge_opacity(time, ridge, segment, 0) for time in times)
            repeated = tuple(ridge_opacity(time+LOGO_CYCLE_MS, ridge, segment, 0) for time in times)
            self.assertEqual(pattern, repeated)
            self.assertGreater(len(set(pattern)), 1)
            patterns.append(pattern)
        self.assertGreater(len(set(patterns)), 4)

    def test_fragment_opacity_is_bounded_and_smooth(self):
        for ridge, segment in ((0, 0), (1, 3), (8, 4), (15, 1)):
            with self.subTest(ridge=ridge, segment=segment):
                values = [ridge_opacity(time, ridge, segment, logo_completion(time))
                          for time in range(0, int(LOGO_CYCLE_MS)+1, 10)]
                self.assertTrue(all(0 <= value <= 1 for value in values))
                self.assertLess(max(abs(after-before) for before, after in zip(values, values[1:])), .2)
                self.assertEqual(ridge_opacity(500, ridge, segment, 2), 1)
                self.assertEqual(ridge_opacity(500, ridge, segment, -1),
                                 ridge_opacity(500, ridge, segment, 0))

    def test_background_appears_holds_then_fades(self):
        self.assertEqual(background_frame(0).fade, 0)
        self.assertGreater(background_frame(2500).fade, .95)
        self.assertLess(background_frame(7100).fade, .05)

    def test_background_loop_is_periodic(self):
        self.assertEqual(background_frame(300), background_frame(7500))

    def test_hidden_window_starts_without_timer(self):
        self.assertFalse(self.window.clock.timer.isActive())

    def test_show_starts_single_timer(self):
        self.window.show()
        self.app.processEvents()
        self.assertTrue(self.window.clock.timer.isActive())
        self.assertEqual(len(self.window.clock.findChildren(type(self.window.clock.timer))), 1)

    def test_hide_pauses_clock(self):
        self.window.show()
        QTest.qWait(45)
        self.window.hide()
        before = self.window.clock.milliseconds
        QTest.qWait(45)
        self.assertEqual(self.window.clock.milliseconds, before)
        self.assertFalse(self.window.clock.timer.isActive())

    def test_minimize_pauses_clock(self):
        self.window.show()
        self.window.showMinimized()
        self.app.processEvents()
        self.assertFalse(self.window.clock.timer.isActive())

    def test_restore_resumes_clock(self):
        self.window.show()
        self.window.showMinimized()
        self.window.showNormal()
        self.app.processEvents()
        self.assertTrue(self.window.clock.timer.isActive())

    def test_reduced_motion_stops_ticks(self):
        self.window.show()
        self.window.clock.set_reduced(True)
        spy = QSignalSpy(self.window.clock.tick)
        QTest.qWait(80)
        self.assertEqual(spy.count(), 0)

    def test_reduced_motion_survives_hide_show(self):
        self.window.clock.set_reduced(True)
        self.window.show()
        self.window.hide()
        self.window.show()
        self.assertFalse(self.window.clock.timer.isActive())

    def test_wheel_keyboard_waits_for_opening_transition(self):
        self.window.show()
        self.window.activateWindow()
        self.app.processEvents()
        navigation = self.window.navigation
        requested = QSignalSpy(navigation.page_requested)
        navigation.set_expanded(True)
        navigation._animation.pause()
        navigation._animation.setCurrentTime(navigation._animation.duration()//4)
        navigation.hub.setFocus()
        self.assertLess(navigation._progress, .95)
        for key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab, Qt.Key.Key_Down, Qt.Key.Key_Right,
                    Qt.Key.Key_Up, Qt.Key.Key_Left):
            with self.subTest(key=key):
                QTest.keyClick(navigation.hub, key)
                self.assertTrue(navigation.hub.hasFocus())
                self.assertFalse(any(button.hasFocus() for button in navigation.buttons.values()))
        QTest.keyClick(navigation.buttons["settings"], Qt.Key.Key_Return)
        self.assertEqual(requested.count(), 0)
        self.assertTrue(navigation.is_expanded)
        self.window.clock.set_reduced(True)
        self.app.processEvents()
        self.assertTrue(navigation.buttons["workspace"].interactive)
        self.assertTrue(navigation.buttons["workspace"].hasFocus())
        self.assertEqual(requested.count(), 0)

    def test_reduced_motion_pause_keeps_logo_phase_until_resume(self):
        self.window.show()
        QTest.qWait(45)
        clock = self.window.clock
        clock.set_reduced(True)
        paused = clock.milliseconds
        frame = logo_frame(paused)
        complete = logo_completion(paused)
        QTest.qWait(50)
        self.assertEqual(clock.milliseconds, paused)
        self.assertEqual(logo_frame(clock.milliseconds), frame)
        self.assertEqual(logo_completion(clock.milliseconds), complete)
        clock.set_reduced(False)
        self.assertTrue(clock.timer.isActive())
        self.assertGreaterEqual(clock.milliseconds, paused)

    def test_hidden_pause_keeps_fragment_phase_until_show(self):
        self.window.show()
        QTest.qWait(45)
        self.window.hide()
        clock = self.window.clock
        paused = clock.milliseconds
        opacity = ridge_opacity(paused, 3, 2, logo_completion(paused))
        QTest.qWait(50)
        self.assertEqual(clock.milliseconds, paused)
        self.assertEqual(ridge_opacity(clock.milliseconds, 3, 2,
                                       logo_completion(clock.milliseconds)), opacity)
        self.window.show()
        self.assertTrue(clock.timer.isActive())
        self.assertGreaterEqual(clock.milliseconds, paused)

    def test_close_stops_timer(self):
        self.window.show()
        self.window.close()
        self.assertFalse(self.window.clock.timer.isActive())

    def test_destroy_releases_timer(self):
        timer = self.window.clock.timer
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertFalse(shiboken6.isValid(timer))

    def test_clock_emits_elapsed_frames(self):
        self.window.show()
        spy = QSignalSpy(self.window.clock.tick)
        QTest.qWait(100)
        self.assertGreaterEqual(spy.count(), 1)
        self.assertGreater(spy.at(spy.count()-1)[0], 0)

    def test_geometry_cache_is_reused_across_frames(self):
        geometry = self.window.geometry_cache
        prefixes = geometry.prefixes
        self.window.show()
        QTest.qWait(80)
        self.assertIs(geometry.prefixes, prefixes)
        self.assertIs(self.window.navigation.logo.geometry, geometry)
        self.assertIs(self.window.background.geometry, geometry)

    def test_background_repaints_bounded_edge_region(self):
        self.window.show()
        self.app.processEvents()
        background = self.window.background
        self.assertFalse(background.dirty_region.contains(background.rect().center()))
        self.assertLess(background.dirty_region.boundingRect().width(), background.width()+1)

    def test_background_uses_predetermined_alternate_slots(self):
        self.window.show()
        slots = self.window.background.placements()
        self.assertEqual(len(slots), 8)
        self.assertEqual(slots, self.window.background.placements())
        self.assertNotEqual(slots[0][0], slots[1][0])

    def test_reduced_static_logo_can_render(self):
        self.window.clock.set_reduced(True)
        self.window.show()
        self.app.processEvents()
        self.assertFalse(self.window.navigation.logo.grab().isNull())


if __name__ == "__main__":
    unittest.main()
