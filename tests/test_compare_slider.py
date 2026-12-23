import os
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from src.app.application import create_application  # noqa: E402
from src.app.widgets.compare_slider import CompareSlider  # noqa: E402


def rgb(value: int, shape=(20, 30)) -> np.ndarray:
    return np.full((*shape, 3), value, np.uint8)


class CompareSliderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application([])

    def setUp(self):
        self.slider = CompareSlider()
        self.slider.resize(400, 330)
        self.slider.set_images(rgb(0), rgb(255))
        self.slider.show()
        self.app.processEvents()

    def tearDown(self):
        self.slider.close()

    def grab_pixel(self, fraction: float) -> int:
        rect = self.slider.image_rect()
        image = self.slider.grab().toImage()
        x = int(rect.left() + rect.width() * fraction)
        y = int(rect.center().y()) + 40  # below the handle
        return image.pixelColor(x, y).red()

    def test_left_of_the_divider_is_original_and_right_is_restored(self):
        self.assertEqual(self.slider.position, 0.5)
        self.assertEqual(self.grab_pixel(0.2), 0)
        self.assertEqual(self.grab_pixel(0.8), 255)

    def test_drag_moves_the_divider_and_clamps_to_the_image(self):
        rect = self.slider.image_rect()
        y = int(rect.center().y())
        QTest.mousePress(self.slider, Qt.MouseButton.LeftButton, pos=QPoint(int(rect.left() + rect.width() * .5), y))
        QTest.mouseMove(self.slider, QPoint(int(rect.left() + rect.width() * .9), y))
        QTest.mouseRelease(self.slider, Qt.MouseButton.LeftButton, pos=QPoint(int(rect.left() + rect.width() * .9), y))
        self.assertAlmostEqual(self.slider.position, .9, delta=.02)
        self.assertEqual(self.grab_pixel(0.8), 0)  # now original up to 90 %
        QTest.mousePress(self.slider, Qt.MouseButton.LeftButton, pos=QPoint(1, y))
        self.assertEqual(self.slider.position, 0.0)

    def test_arrow_keys_step_and_home_recenters(self):
        self.slider.setFocus()
        QTest.keyClick(self.slider, Qt.Key.Key_Right)
        self.assertAlmostEqual(self.slider.position, .55)
        QTest.keyClick(self.slider, Qt.Key.Key_Home)
        self.assertEqual(self.slider.position, .5)

    def test_mismatched_or_missing_images(self):
        with self.assertRaises(ValueError):
            self.slider.set_images(rgb(0), rgb(0, (10, 10)))
        self.slider.set_images(None, None)
        self.assertFalse(self.slider.has_images)
        self.assertTrue(self.slider.image_rect().isEmpty())


if __name__ == "__main__":
    unittest.main()
