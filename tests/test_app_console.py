"""Qt console interactions and truthful readiness; fixtures are synthetic pixels."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QRect, Qt, QThreadPool
from PySide6.QtTest import QSignalSpy, QTest

from src.app.application import create_application
from src.app.main_window import MainWindow
from src.app.pages.command_center import RestorationControls
from src.app.state import ModuleAvailability
from src.app.text import TEXT
from src.common.contracts import DamageType, RestorationRequest, Severity
from src.integration import Availability, DamageClassifierService


class ConsoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        # The adapter API is present but no checkpoint is: these tests cover
        # manual labels, whatever models/ holds on the machine running them.
        no_model = DamageClassifierService(self.folder/"no-model"/"damage_classifier.pt")
        self.window = MainWindow(ModuleAvailability(restoration=Availability.AVAILABLE,
                                                    classification=Availability.AVAILABLE),
                                 classifier=no_model)
        self.window.clock.set_reduced(True)
        self.window.show()
        self.window.activateWindow()
        self.app.processEvents()
        self.controls = self.window.command_center.controls
        self.panel = self.window.command_center.viewport_panel

    def tearDown(self):
        QThreadPool.globalInstance().waitForDone(5000)
        self.app.processEvents()
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.temp.cleanup()

    @staticmethod
    def pixels(value=0):
        return (np.arange(96*128, dtype=np.uint8).reshape(96, 128)+value).astype(np.uint8)

    def select_damage(self, member):
        self.controls.damage.setCurrentIndex(self.controls.damage.findData(member))
        self.app.processEvents()

    def request(self, image, *, excluded=False, damage=None, severity=None):
        return RestorationRequest(image,
                                  damage if damage is not None else self.controls.damage.currentData(),
                                  severity if severity is not None else self.controls.severity.currentData(),
                                  None, np.full(image.shape, excluded, bool))

    def reveal(self, widget):
        self.window.workspace_scroll.ensureWidgetVisible(widget)
        self.app.processEvents()

    def load(self, path):
        finished = QSignalSpy(self.panel.load_finished)
        self.assertTrue(self.panel.load_image(path))
        self.assertFalse(self.controls.damage.isEnabled())
        for _ in range(200):
            if finished.count():
                break
            QTest.qWait(10)
        self.assertEqual(finished.count(), 1)
        return finished.at(0)[0]

    def test_damage_tiles_use_real_enums_and_keep_combo_selection_synchronized(self):
        self.assertEqual([self.controls.damage.itemData(i)
                          for i in range(self.controls.damage.count())], list(DamageType))
        self.assertEqual(set(self.controls.damage_buttons), set(DamageType))
        for member, button in self.controls.damage_buttons.items():
            with self.subTest(damage=member):
                self.reveal(button)
                self.assertTrue(button.isVisible())
                self.assertTrue(button.accessibleName())
                QTest.mouseClick(button, Qt.MouseButton.LeftButton)
                self.assertIs(self.controls.damage.currentData(), member)
                self.assertEqual([key for key, tile in self.controls.damage_buttons.items()
                                  if tile.isChecked()], [member])
        self.select_damage(DamageType.BLUR)
        self.assertTrue(self.controls.damage_buttons[DamageType.BLUR].isChecked())
        self.assertFalse(self.controls.damage_buttons[DamageType.LOW_CONTRAST].isChecked())

    def test_damage_gallery_supports_keyboard_focus_and_space_selection(self):
        clean = self.controls.damage_buttons[DamageType.CLEAN]
        blur = self.controls.damage_buttons[DamageType.BLUR]
        self.reveal(clean)
        clean.setFocus()
        QTest.keyClick(clean, Qt.Key.Key_Right)
        self.assertTrue(blur.hasFocus())
        QTest.keyClick(blur, Qt.Key.Key_Space)
        self.assertIs(self.controls.damage.currentData(), DamageType.BLUR)
        self.assertTrue(blur.isChecked())
        QTest.keyClick(blur, Qt.Key.Key_Left)
        self.assertTrue(clean.hasFocus())
        QTest.keyClick(clean, Qt.Key.Key_Space)
        self.assertIs(self.controls.damage.currentData(), DamageType.CLEAN)

    def test_severity_rules_and_valid_damaged_selection_are_preserved(self):
        severity = self.controls.severity
        self.assertEqual([severity.itemData(i) for i in range(severity.count())], [Severity.NONE])
        self.assertFalse(severity.isEnabled())
        self.select_damage(DamageType.NOISE)
        self.assertTrue(severity.isEnabled())
        self.assertEqual([severity.itemData(i) for i in range(severity.count())],
                         [Severity.MILD, Severity.MODERATE, Severity.SEVERE])
        severity.setCurrentIndex(severity.findData(Severity.SEVERE))
        self.select_damage(DamageType.LOW_CONTRAST)
        self.assertIs(severity.currentData(), Severity.SEVERE)
        self.select_damage(DamageType.CLEAN)
        self.assertIs(severity.currentData(), Severity.NONE)
        self.assertFalse(severity.isEnabled())

    def test_handlers_source_and_valid_request_are_all_required(self):
        # The window binds the real workflow; start from an unbound console.
        self.controls.bind_actions()
        self.select_damage(DamageType.NOISE)
        image = self.pixels()
        self.controls.set_source(image, exclusion_mask=np.zeros(image.shape, bool))
        self.assertFalse(self.controls.source_image.flags.writeable)
        np.testing.assert_array_equal(self.controls.source_image, image)
        request = self.request(image)
        self.controls.set_prepared_request(request)
        self.assertFalse(self.controls.mask_button.isEnabled())
        self.assertFalse(self.controls.restore_button.isEnabled())
        mask_calls, restore_calls = [], []
        self.controls.bind_actions(mask_editor=lambda: mask_calls.append(True),
                                   restoration=restore_calls.append)
        self.assertTrue(self.controls.mask_button.isEnabled())
        self.assertTrue(self.controls.restore_button.isEnabled())
        self.reveal(self.controls.mask_button)
        QTest.mouseClick(self.controls.mask_button, Qt.MouseButton.LeftButton)
        self.assertEqual(mask_calls, [True])
        self.reveal(self.controls.restore_button)
        QTest.mouseClick(self.controls.restore_button, Qt.MouseButton.LeftButton)
        self.assertEqual(len(restore_calls), 1)
        self.assertIs(restore_calls[0], request)
        self.assertFalse(request.exclusion_mask.flags.writeable)
        self.controls.bind_actions()
        self.assertFalse(self.controls.mask_button.isEnabled())
        self.assertFalse(self.controls.restore_button.isEnabled())

    def test_note_guides_each_next_step_and_highlights_the_mask_button(self):
        self.assertEqual(self.controls.note.text(), TEXT["guide_open"])
        image = self.pixels()
        self.controls.set_source(image, exclusion_mask=np.ones(image.shape, bool))
        self.assertEqual(self.controls.note.text(), TEXT["guide_mask"])
        self.assertTrue(self.controls.mask_button.property("primary"))
        verified = np.zeros(image.shape, bool)
        self.controls.set_source(image, exclusion_mask=verified)
        self.select_damage(DamageType.CLEAN)
        self.controls.set_prepared_request(self.request(image))
        self.assertFalse(self.controls.mask_button.property("primary"))
        self.assertEqual(self.controls.note.text(), TEXT["guide_labels"])
        self.select_damage(DamageType.NOISE)
        self.controls.set_prepared_request(self.request(image))
        self.assertTrue(self.controls.restore_button.isEnabled())
        self.assertEqual(self.controls.note.text(), TEXT["guide_ready"])

    def test_invalid_requests_and_changes_invalidate_preparation(self):
        self.select_damage(DamageType.NOISE)
        image = self.pixels()
        self.controls.set_source(image, exclusion_mask=np.zeros(image.shape, bool))
        valid = self.request(image)
        self.controls.set_prepared_request(valid)
        wrong_source = self.request(self.pixels(1))
        wrong_damage = self.request(image, damage=DamageType.BLUR)
        wrong_severity = self.request(image, severity=Severity.SEVERE)
        for candidate in (object(), wrong_source, wrong_damage, wrong_severity):
            with self.subTest(candidate=type(candidate).__name__):
                with self.assertRaises((TypeError, ValueError)):
                    self.controls.set_prepared_request(candidate)
                self.assertIs(self.controls.prepared_request, valid)
        self.controls.severity.setCurrentIndex(self.controls.severity.findData(Severity.MODERATE))
        self.assertIsNone(self.controls.prepared_request)
        valid = self.request(image)
        self.controls.set_prepared_request(valid)
        self.select_damage(DamageType.BLUR)
        self.assertIsNone(self.controls.prepared_request)
        valid = self.request(image)
        self.controls.set_prepared_request(valid)
        self.controls.set_source(self.pixels(2))
        self.assertIsNone(self.controls.prepared_request)
        self.assertFalse(self.controls.restore_button.isEnabled())
        with self.assertRaises(ValueError):
            self.controls.set_prepared_request(valid)
        self.controls.set_source(None)
        self.assertIsNone(self.controls.source_image)
        self.assertFalse(self.controls.mask_button.isEnabled())

    def test_unknown_and_fully_excluded_masks_do_not_enable_restoration(self):
        self.select_damage(DamageType.NOISE)
        self.controls.bind_actions(mask_editor=lambda: None, restoration=lambda request: None)
        image = self.pixels()
        self.controls.set_source(image)
        self.assertTrue(self.controls.mask_button.isEnabled())
        self.assertFalse(self.controls.restore_button.isEnabled())
        self.assertIsNone(self.controls.prepared_request)
        self.assertTrue(self.controls.mask_status.text())
        self.controls.set_prepared_request(self.request(image, excluded=True))
        self.assertFalse(self.controls.restore_button.isEnabled())
        excluded = np.ones(image.shape, bool)
        excluded[20:30, 20:30] = False
        request = RestorationRequest(image, DamageType.NOISE, Severity.MILD, None, excluded)
        self.controls.set_prepared_request(request)
        self.assertTrue(self.controls.restore_button.isEnabled())

    def test_busy_and_failed_loading_preserve_preparation_but_new_source_clears_it(self):
        self.select_damage(DamageType.NOISE)
        image = self.pixels()
        self.panel.viewport.set_image(image)
        self.app.processEvents()
        self.controls.bind_actions(mask_editor=lambda: None, restoration=lambda request: None)
        request = self.request(image)
        self.controls.set_prepared_request(request)
        source = self.controls.source_image
        self.controls.set_busy(True)
        self.assertFalse(self.controls.damage.isEnabled())
        self.assertFalse(self.controls.severity.isEnabled())
        self.assertTrue(all(not button.isEnabled() for button in self.controls.damage_buttons.values()))
        self.assertFalse(self.controls.mask_button.isEnabled())
        self.assertFalse(self.controls.restore_button.isEnabled())
        self.controls.set_busy(False)
        self.assertIs(self.controls.prepared_request, request)
        self.assertTrue(self.controls.restore_button.isEnabled())
        self.assertFalse(self.load(self.folder / "missing.png"))
        self.assertIs(self.controls.source_image, source)
        self.assertIs(self.controls.prepared_request, request)
        self.assertTrue(self.controls.restore_button.isEnabled())
        replacement = self.pixels(3)
        success, encoded = cv2.imencode(".png", replacement)
        self.assertTrue(success)
        path = self.folder / "sentetik_konsol.png"
        path.write_bytes(encoded.tobytes())
        self.assertTrue(self.load(path))
        np.testing.assert_array_equal(self.controls.source_image, replacement)
        # The workspace prepares a fresh request for the new source; with no
        # verified pixels yet, restoration stays unavailable.
        self.assertIsNot(self.controls.prepared_request, request)
        if self.controls.prepared_request is not None:
            np.testing.assert_array_equal(self.controls.prepared_request.image, replacement)
        self.assertFalse(self.controls.restore_button.isEnabled())
        self.assertTrue(self.controls.damage.isEnabled())

    def test_console_wraps_without_horizontal_overflow_and_controls_remain_reachable(self):
        for size in ((1440, 900), (900, 560)):
            with self.subTest(size=size):
                self.window.resize(*size)
                self.app.processEvents()
                tiles = list(self.controls.damage_buttons.values())
                if size[0] == 900:
                    self.assertGreater(len({tile.mapTo(self.controls, QPoint()).y() for tile in tiles}), 1)
                for widget in tiles + [self.controls.damage, self.controls.severity,
                                       self.controls.mask_button, self.controls.restore_button]:
                    self.reveal(widget)
                    bounds = QRect(widget.mapTo(self.controls, QPoint()), widget.size())
                    self.assertTrue(self.controls.rect().contains(bounds))
                    scroll_view = self.window.workspace_scroll.viewport()
                    self.assertTrue(scroll_view.rect().contains(widget.mapTo(scroll_view, widget.rect().center())))
                self.assertEqual(self.window.workspace_scroll.horizontalScrollBar().maximum(), 0)

    def test_api_availability_does_not_claim_a_connected_model_or_actions(self):
        self.assertEqual(self.controls.classification_status.text(), TEXT["classification_api_ready"])
        self.assertIn("No model connected", self.controls.model_status.text())
        self.assertFalse(self.controls.mask_button.isEnabled())
        self.assertFalse(self.controls.restore_button.isEnabled())
        other = RestorationControls(ModuleAvailability())
        try:
            self.assertEqual(other.classification_status.text(), TEXT["classification_api_pending"])
            self.assertIn("No model connected", other.model_status.text())
            self.assertFalse(other.restore_button.isEnabled())
        finally:
            other.deleteLater()


if __name__ == "__main__":
    unittest.main()
