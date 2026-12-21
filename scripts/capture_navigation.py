"""Capture the actual native Qt window, without generated or edited imagery.

Run from the repository root: python -B scripts/capture_navigation.py
Screenshots are local development artifacts in ignored outputs/phase3/.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QPoint, QTimer, Qt
from PySide6.QtTest import QTest

from src.app.application import create_application
from src.app.main_window import MainWindow
from src.app.theme import LAYOUT


def main() -> int:
    application = create_application([])
    if application.platformName() == "offscreen":
        raise RuntimeError("Native screenshots require the Windows Qt platform.")
    output = Path(__file__).resolve().parents[1] / "outputs" / "phase3"
    output.mkdir(parents=True, exist_ok=True)
    window = MainWindow()
    window.clock.set_reduced(True)
    screen = application.primaryScreen()
    available = screen.availableGeometry()
    window.resize(min(LAYOUT.default_window_width, available.width()-48),
                  min(LAYOUT.default_window_height, available.height()-64))
    window.move(available.center()-window.rect().center())
    window.show()
    window.raise_()
    window.activateWindow()
    errors = []

    def capture(name: str) -> None:
        application.processEvents()
        # QScreen captures the native window's displayed pixels at its actual DPR.
        pixmap = window.screen().grabWindow(int(window.winId()))
        path = output / (name + ".png")
        if pixmap.isNull() or not pixmap.save(str(path)):
            raise RuntimeError("Native capture failed: " + name)
        print(f"{path.name}: {pixmap.width()}x{pixmap.height()}, DPR={pixmap.devicePixelRatio()}")

    def run() -> None:
        try:
            viewport = window.command_center.viewport_panel.viewport
            position = viewport.mapToGlobal(QPoint())
            QTest.qWait(200)
            capture("menu-closed")
            QTest.mouseClick(window.navigation.hub, Qt.MouseButton.LeftButton,
                             pos=QPoint(38, 38))
            QTest.qWait(200)
            assert window.navigation.is_expanded
            assert viewport.mapToGlobal(QPoint()) == position
            capture("menu-open")
            window.navigation.set_expanded(False)
            window.resize(LAYOUT.minimum_window_width, LAYOUT.minimum_window_height)
            window.move(available.center()-window.rect().center())
            QTest.qWait(200)
            capture("menu-compact-closed")
            window.navigation.set_expanded(True)
            QTest.qWait(200)
            capture("menu-compact-open")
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
