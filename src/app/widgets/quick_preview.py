"""Read-only, single-image restoration. Never feeds matching or verification."""
import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot
from PySide6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout

from src.app.pages.quality_page import HeatmapView
from src.app.widgets.primitives import action, label
from src.app.theme import TYPE
from src.classification.quick import MODEL
from src.restoration.automatic import restore_preview


class _Signals(QObject):
    done = Signal(object, str)


class _Job(QRunnable):
    def __init__(self, image):
        super().__init__()
        self.image = image
        self.signals = _Signals()

    def run(self):
        if not MODEL.is_file():
            self.signals.done.emit(None, "Missing models/quick_v1.xml. Install the local Fix Blur model.")
            return
        try:
            model = cv2.ml.RTrees_load(str(MODEL))
            result = restore_preview(model, self.image)
        except ValueError as exc:
            self.signals.done.emit(None, str(exc))
        except Exception:
            self.signals.done.emit(None, "Fix Blur failed. Check the local model or use Manual Selection.")
        else:
            self.signals.done.emit(result, "")


class QuickPreview(QDialog):
    def __init__(self, image, parent=None):
        super().__init__(parent)
        self.image = image
        self.setWindowTitle("RidgeRevive · Fix Blur")
        self.resize(920, 610)
        column = QVBoxLayout(self)
        column.setContentsMargins(24, 20, 24, 20)
        self.status = label("Analyzing the fingerprint…", size=TYPE.subheading, bold=True)
        self.status.setWordWrap(True)
        column.addWidget(self.status)
        row = QHBoxLayout()
        self.left = HeatmapView("Original")
        self.right = HeatmapView("Restored preview")
        self.left.set_overlay(np.repeat(image[..., None], 3, axis=2))
        row.addWidget(self.left)
        row.addWidget(self.right)
        column.addLayout(row, 1)
        self.note = label("Estimated pixels are for visual review only. Matching and verification are unchanged.",
                          size=TYPE.caption, role="secondary")
        self.note.setWordWrap(True)
        column.addWidget(self.note)
        close = action("Back to workspace")
        close.clicked.connect(self.accept)
        column.addWidget(close)
        self.job = _Job(image)
        self.job.signals.done.connect(self.display)
        QThreadPool.globalInstance().start(self.job)

    @Slot(object, str)
    def display(self, result, error):
        if result is None:
            self.status.setText(error)
            return
        kind, level, vote, mask, output = result
        if mask is None:
            message = "Uncertain detection" if vote < .40 else kind.replace('_',' ').title()
            self.status.setText(message + " · No edits made")
            self.right.caption = "Unchanged"
            self.note.setText("No reliable blur region found. Review the image in Manual Selection.")
        else:
            changed = np.count_nonzero(output != self.image)
            self.status.setText(f"{kind.replace('_',' ').title()} · {level.title()}  |  "
                                f"{vote:.0%} tree vote  |  {changed:,} pixels changed")
            if not changed:
                self.right.caption = "Unchanged"
        self.right.set_overlay(np.repeat(output[..., None], 3, axis=2))
