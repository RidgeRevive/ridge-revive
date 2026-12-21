"""Capture the native Qt console with real manual selections and pending bindings."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QSignalSpy, QTest

from src.app.application import create_application
from src.app.main_window import MainWindow
from src.app.theme import LAYOUT
from src.common.contracts import DamageType, Severity


def main() -> int:
    application = create_application([])
    if application.platformName() == "offscreen":
        raise RuntimeError("Native screenshots require the Windows Qt platform.")
    output = Path(__file__).resolve().parents[1] / "outputs" / "phase5"
    output.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[-1:1:160j, -1:1:240j]
    pixels = np.clip(150+55*np.sin(xx*20+yy*4), 0, 255).astype(np.uint8)
    fixture = output / "sentetik_kaynak.png"
    image = QImage(pixels.data, 240, 160, 240, QImage.Format.Format_Grayscale8).copy()
    if not image.save(str(fixture)):
        raise RuntimeError("Cannot save the synthetic fixture")
    window = MainWindow()
    window.clock.set_reduced(True)
    available = application.primaryScreen().availableGeometry()
    window.resize(min(LAYOUT.default_window_width, available.width()-48),
                  min(LAYOUT.default_window_height, available.height()-64))
    window.move(available.center()-window.rect().center())
    window.show()
    window.raise_()
    window.activateWindow()
    controls = window.command_center.controls
    errors = []

    def capture(name: str) -> None:
        application.processEvents()
        window.workspace_scroll.ensureWidgetVisible(controls, 0, 0)
        QTest.qWait(200)
        pixmap = window.screen().grabWindow(int(window.winId()))
        if pixmap.isNull() or not pixmap.save(str(output / (name+".png"))):
            raise RuntimeError("Native capture failed: "+name)
        print(f"{name}: {pixmap.width()}x{pixmap.height()}, DPR={pixmap.devicePixelRatio()}")

    def run() -> None:
        try:
            panel = window.command_center.viewport_panel
            finished = QSignalSpy(panel.load_finished)
            assert panel.load_image(fixture)
            for _ in range(300):
                if finished.count():
                    break
                QTest.qWait(10)
            assert finished.count() == 1 and finished.at(0)[0]
            window.workspace_scroll.ensureWidgetVisible(controls.damage_buttons[DamageType.NOISE])
            QTest.mouseClick(controls.damage_buttons[DamageType.NOISE], Qt.MouseButton.LeftButton)
            controls.severity.setCurrentIndex(controls.severity.findData(Severity.MODERATE))
            assert controls.damage.currentData() is DamageType.NOISE
            assert controls.severity.currentData() is Severity.MODERATE
            assert not controls.mask_button.isEnabled() and not controls.restore_button.isEnabled()
            capture("console-desktop")
            QTest.mouseClick(controls.damage_buttons[DamageType.CLEAN], Qt.MouseButton.LeftButton)
            assert controls.severity.currentData() is Severity.NONE and not controls.severity.isEnabled()
            capture("console-clean")
            window.resize(900, min(700, available.height()-64))
            window.move(available.center()-window.rect().center())
            application.processEvents()
            capture("console-compact")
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
