"""Native Qt captures of original pixel details and actual integration results."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PySide6.QtCore import QPointF, QTimer, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QSignalSpy, QTest

from src.app.application import create_application
from src.app.main_window import MainWindow
from src.app.theme import LAYOUT
from src.common.contracts import DamageType, Severity
from src.integration import IntegrationPipeline, create_request
from src.restoration import AdaptiveRestorer


def main() -> int:
    application = create_application([])
    if application.platformName() == "offscreen":
        raise RuntimeError("Native screenshots require the Windows Qt platform.")
    output = Path(__file__).resolve().parents[1] / "outputs" / "phase6"
    output.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[-1:1:192j, -1:1:256j]
    pixels = np.clip(155+62*np.sin(xx*34+yy*5+np.sin(yy*6)*2)+12*yy, 0, 255).astype(np.uint8)
    fixture = output / "sentetik_piksel_ornegi.png"
    image = QImage(pixels.data, 256, 192, 256, QImage.Format.Format_Grayscale8).copy()
    if not image.save(str(fixture)):
        raise RuntimeError("Cannot save the synthetic source")
    window = MainWindow()
    window.clock.set_reduced(True)
    available = application.primaryScreen().availableGeometry()
    window.resize(min(LAYOUT.default_window_width, available.width()-48),
                  min(LAYOUT.default_window_height, available.height()-64))
    window.move(available.center()-window.rect().center())
    window.show()
    window.raise_()
    window.activateWindow()
    page = window.command_center
    panel = page.viewport_panel
    viewport = panel.viewport
    errors = []

    def capture(name: str) -> None:
        application.processEvents()
        window.workspace_scroll.verticalScrollBar().setValue(0)
        QTest.qWait(200)
        pixmap = window.screen().grabWindow(int(window.winId()))
        if pixmap.isNull() or not pixmap.save(str(output / (name+".png"))):
            raise RuntimeError("Native capture failed: "+name)
        print(f"{name}: {pixmap.width()}x{pixmap.height()}, DPR={pixmap.devicePixelRatio()}")

    def run() -> None:
        try:
            capture("inspector-empty")
            finished = QSignalSpy(panel.load_finished)
            assert panel.load_image(fixture)
            for _ in range(300):
                if finished.count():
                    break
                QTest.qWait(10)
            assert finished.count() == 1 and finished.at(0)[0]
            rect = viewport.image_rect()
            point = QPointF(rect.left()+rect.width()*.42, rect.top()+rect.height()*.52)
            QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=point.toPoint())
            assert not page.inspector.detail_view.crop_image.isNull()
            capture("inspector-source")
            # This synthetic calibration fixture explicitly supplies its own
            # verified interior. Ordinary image loading still excludes all pixels.
            excluded = np.ones(pixels.shape, bool)
            excluded[8:-8, 8:-8] = False
            request = create_request(pixels, DamageType.CLEAN, Severity.NONE, exclusion_mask=excluded)
            result = IntegrationPipeline(AdaptiveRestorer()).run(request)
            page.set_integration_result(result, request=request)
            print(f"Actual result: quality={result.quality.after.score}, coverage={result.coverage}, analysis={result.analysis_coverage}")
            capture("inspector-result")
            window.resize(900, min(700, available.height()-64))
            window.move(available.center()-window.rect().center())
            application.processEvents()
            capture("inspector-compact")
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
