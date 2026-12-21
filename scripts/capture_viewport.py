"""Capture empty and asynchronously loaded states from the native Qt window.

The saved source is a synthetic grayscale calibration image, never biometric
data or a simulated restoration result. Artifacts stay in outputs/phase4/.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QImage
from PySide6.QtTest import QSignalSpy, QTest

from src.app.application import create_application
from src.app.main_window import MainWindow
from src.app.theme import LAYOUT


def main() -> int:
    application = create_application([])
    if application.platformName() == "offscreen":
        raise RuntimeError("Native screenshots require the Windows Qt platform.")
    output = Path(__file__).resolve().parents[1] / "outputs" / "phase4"
    output.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[-1:1:480j, -1:1:720j]
    radius = np.sqrt((xx*1.25)**2+(yy*.85)**2)
    pixels = np.clip(165+55*np.sin(24*radius)+30*xx, 0, 255).astype(np.uint8)
    pixels[:4, :] = pixels[-4:, :] = pixels[:, :4] = pixels[:, -4:] = 24
    for y, x, ink in ((4, 4, 40), (4, 692, 100), (452, 4, 170), (452, 692, 245)):
        pixels[y:y+24, x:x+24] = ink
    fixture = output / "sentetik_onizleme.png"
    image = QImage(pixels.data, 720, 480, 720, QImage.Format.Format_Grayscale8).copy()
    if not image.save(str(fixture)):
        raise RuntimeError("Cannot write the synthetic preview fixture")
    window = MainWindow()
    window.clock.set_reduced(True)
    available = application.primaryScreen().availableGeometry()
    window.resize(min(LAYOUT.default_window_width, available.width()-48),
                  min(LAYOUT.default_window_height, available.height()-64))
    window.move(available.center()-window.rect().center())
    window.show()
    window.raise_()
    window.activateWindow()
    panel = window.command_center.viewport_panel
    errors = []

    def capture(name: str) -> None:
        application.processEvents()
        QTest.qWait(150)
        pixmap = window.screen().grabWindow(int(window.winId()))
        if pixmap.isNull() or not pixmap.save(str(output / (name + ".png"))):
            raise RuntimeError("Native capture failed: " + name)
        print(f"{name}: {pixmap.width()}x{pixmap.height()}, DPR={pixmap.devicePixelRatio()}")

    def run() -> None:
        try:
            capture("viewport-empty")
            finished = QSignalSpy(panel.load_finished)
            assert panel.load_image(fixture)
            for _ in range(300):
                if finished.count():
                    break
                QTest.qWait(10)
            assert finished.count() == 1 and finished.at(0)[0]
            assert np.array_equal(panel.viewport.original_image, pixels)
            assert panel.viewport.view_rect().adjusted(-.001, -.001, .001, .001).contains(
                panel.viewport.image_rect())
            assert not panel.compare_button.isEnabled()
            capture("viewport-loaded")
            window.command_center.set_focus_mode(True)
            capture("viewport-loaded-focus")
            window.command_center.set_focus_mode(False)
            window.resize(LAYOUT.minimum_window_width, LAYOUT.minimum_window_height)
            window.move(available.center()-window.rect().center())
            capture("viewport-loaded-compact")
        except Exception as error:
            errors.append(error)
        finally:
            window.close()
            application.quit()

    QTimer.singleShot(300, run)
    application.exec()
    if errors:
        raise errors[0]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
