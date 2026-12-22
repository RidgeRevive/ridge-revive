"""Paint the verification mask, and an optional damage mask, over the source image.

The editor only records the user's own declarations. It never infers which
pixels are trustworthy. Importing damage never changes verification.
"""
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup, QDialog, QHBoxLayout, QLabel, QRadioButton, QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

from src.app.text import TEXT
from src.app.theme import COLORS, SPACE, TYPE, color
from src.app.widgets.primitives import action, label

VERIFY, UNVERIFY, DAMAGE, UNDAMAGE = "verify", "unverify", "damage", "undamage"


class MaskCanvas(QWidget):
    """Aspect-fit source image with translucent verified and damage overlays."""

    changed = Signal()

    def __init__(self, image: np.ndarray, verified: np.ndarray, damage: np.ndarray, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)
        height, width = image.shape
        self._image = QImage(np.ascontiguousarray(image).data, width, height, width,
                             QImage.Format.Format_Grayscale8).copy()
        # uint8 planes so OpenCV can draw brush strokes directly.
        self.verified = verified.astype(np.uint8)
        self.damage = damage.astype(np.uint8)
        self.tool = VERIFY
        self.brush = max(4, round(min(width, height)*.04))
        self._last: QPointF | None = None
        self._hover: QPointF | None = None
        self._overlay = QImage()
        self._rebuild_overlay()

    def image_rect(self) -> QRectF:
        width, height = self._image.width(), self._image.height()
        scale = min(self.width()/width, self.height()/height)
        return QRectF((self.width()-width*scale)/2, (self.height()-height*scale)/2, width*scale, height*scale)

    def _source(self, point: QPointF) -> QPointF:
        rect = self.image_rect()
        scale = rect.width()/self._image.width()
        return QPointF((point.x()-rect.left())/scale, (point.y()-rect.top())/scale)

    def _rebuild_overlay(self) -> None:
        height, width = self.verified.shape
        rgba = np.zeros((height, width, 4), np.uint8)
        verified, damage = self.verified.astype(bool), self.damage.astype(bool)
        rgba[verified] = (46, 170, 110, 90)
        rgba[damage] = (226, 64, 64, 130)
        self._overlay = QImage(rgba.data, width, height, width*4, QImage.Format.Format_RGBA8888).copy()

    def _stroke(self, start: QPointF, end: QPointF) -> None:
        plane = self.verified if self.tool in (VERIFY, UNVERIFY) else self.damage
        value = 1 if self.tool in (VERIFY, DAMAGE) else 0
        a = (round(start.x()), round(start.y()))
        b = (round(end.x()), round(end.y()))
        cv2.line(plane, a, b, value, thickness=max(1, self.brush*2), lineType=cv2.LINE_8)
        cv2.circle(plane, b, self.brush, value, thickness=-1)
        self._rebuild_overlay()
        self.update()
        self.changed.emit()

    def fill_verified(self, value: bool) -> None:
        self.verified[:] = 1 if value else 0
        self._rebuild_overlay()
        self.update()
        self.changed.emit()

    def clear_damage(self) -> None:
        self.damage[:] = 0
        self._rebuild_overlay()
        self.update()
        self.changed.emit()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._last = self._source(event.position())
            self._stroke(self._last, self._last)

    def mouseMoveEvent(self, event):
        self._hover = event.position()
        if self._last is not None and event.buttons() & Qt.MouseButton.LeftButton:
            point = self._source(event.position())
            self._stroke(self._last, point)
            self._last = point
        else:
            self.update()

    def mouseReleaseEvent(self, event):
        self._last = None

    def leaveEvent(self, event):
        self._hover = None
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), color(COLORS.canvas))
        rect = self.image_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.drawImage(rect, self._image)
        painter.drawImage(rect, self._overlay)
        if self._hover is not None and rect.contains(self._hover):
            radius = self.brush*rect.width()/self._image.width()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor(COLORS.blue), 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(self._hover, radius, radius)


class MaskEditorDialog(QDialog):
    """Return an exclusion mask (True = not verified) and an optional damage mask."""

    def __init__(self, image: np.ndarray, exclusion_mask: np.ndarray,
                 damage_mask: np.ndarray | None, *, damage_needed: bool,
                 source_path: Path | None = None, damage_tools: bool = True, title: str | None = None, parent=None):
        super().__init__(parent)
        self.dataset_blur = None
        self.setWindowTitle(title or TEXT["mask_editor_title"])
        self.setModal(True)
        self.resize(980, 760)
        damage = np.zeros(image.shape, bool) if damage_mask is None else damage_mask
        self.canvas = MaskCanvas(image, ~exclusion_mask, damage, self)
        column = QVBoxLayout(self)
        column.setContentsMargins(SPACE.xl, SPACE.lg, SPACE.xl, SPACE.lg)
        column.setSpacing(SPACE.md)
        help_text = label(TEXT["mask_editor_help"] + ("\n" + TEXT["mask_editor_damage_help"] if damage_needed else ""),
                          size=TYPE.caption, role="secondary")
        help_text.setWordWrap(True)
        column.addWidget(help_text)
        if damage_tools and source_path and source_path.parent.name == "images":
            mask_path = source_path.parent.parent / "masks" / (source_path.stem + "__damage.png")
            if mask_path.is_file():
                level = next((v for v in ("mild", "moderate", "severe")
                              if source_path.stem.endswith("__blur__" + v)), None)
                load = action(f"Load dataset mask + Blur · {level.title()}" if level else "Load dataset mask")
                load.setToolTip("Replace the red layer with the paired damage mask. Verification stays unchanged.")
                load.clicked.connect(lambda: self.load_dataset_mask(mask_path, load, level))
                column.addWidget(load)

        tools = QHBoxLayout()
        tools.setSpacing(SPACE.md)
        self._tools = QButtonGroup(self)
        for key, text in ((VERIFY, TEXT["mask_tool_verify"]), (UNVERIFY, TEXT["mask_tool_unverify"]),
                          (DAMAGE, TEXT["mask_tool_damage"]), (UNDAMAGE, TEXT["mask_tool_undamage"])):
            if key in (DAMAGE, UNDAMAGE) and not damage_tools:
                continue
            button = QRadioButton(text)
            button.setProperty("tool", key)
            button.setChecked(key == VERIFY)
            self._tools.addButton(button)
            tools.addWidget(button)
        self._tools.buttonClicked.connect(lambda button: setattr(self.canvas, "tool", button.property("tool")))
        tools.addStretch()
        tools.addWidget(label(TEXT["mask_brush"], size=TYPE.caption))
        self.brush = QSlider(Qt.Orientation.Horizontal)
        self.brush.setRange(1, max(2, min(image.shape)//4))
        self.brush.setValue(min(self.brush.maximum(), self.canvas.brush))
        self.brush.setFixedWidth(160)
        self.brush.valueChanged.connect(lambda value: setattr(self.canvas, "brush", value))
        tools.addWidget(self.brush)
        column.addLayout(tools)
        column.addWidget(self.canvas, 1)

        footer = QHBoxLayout()
        footer.setSpacing(SPACE.sm)
        verify_all = action(TEXT["mask_verify_all"])
        verify_all.clicked.connect(lambda: self.canvas.fill_verified(True))
        clear = action(TEXT["mask_clear"])
        clear.clicked.connect(lambda: self.canvas.fill_verified(False))
        clear_damage = action(TEXT["mask_clear_damage"])
        clear_damage.clicked.connect(self.canvas.clear_damage)
        for button in (verify_all, clear) + ((clear_damage,) if damage_tools else ()):
            footer.addWidget(button)
        self.summary = QLabel()
        self.summary.setProperty("role", "secondary")
        footer.addWidget(self.summary, 1)
        cancel = action(TEXT["cancel"])
        cancel.clicked.connect(self.reject)
        apply = action(TEXT["mask_apply"], primary=True)
        apply.clicked.connect(self.accept)
        footer.addWidget(cancel)
        footer.addWidget(apply)
        column.addLayout(footer)
        self.canvas.changed.connect(self._update_summary)
        self._update_summary()

    def load_dataset_mask(self, path, button, level=None):
        """Only import a same-size binary PNG into the editable damage layer."""
        try:
            if path.stat().st_size > 2_000_000:
                raise ValueError
            raw = path.read_bytes()
            h, w = self.canvas.damage.shape
            if (raw[:8] != b"\x89PNG\r\n\x1a\n" or int.from_bytes(raw[16:20], "big") != w
                    or int.from_bytes(raw[20:24], "big") != h):
                raise ValueError
            mask = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
            if (mask is None or mask.shape != (h, w) or not mask.any()
                    or not np.isin(mask, [0, 255]).all()):
                raise ValueError
        except (OSError, ValueError, cv2.error):
            button.setText("Invalid dataset mask · paint manually")
            return
        self.canvas.damage[:] = mask != 0
        self.canvas._rebuild_overlay()
        self.canvas.update()
        self.canvas.changed.emit()
        self.dataset_blur = level
        button.setText(f"Mask loaded · Blur · {level.title()} · reload" if level else "Dataset mask loaded · reload")

    def _update_summary(self) -> None:
        total = self.canvas.verified.size
        self.summary.setText(TEXT["mask_summary"].format(
            verified=f"{int(np.count_nonzero(self.canvas.verified)):,}", total=f"{total:,}",
            damage=f"{int(np.count_nonzero(self.canvas.damage)):,}"))

    @property
    def exclusion_mask(self) -> np.ndarray:
        return ~self.canvas.verified.astype(bool)

    @property
    def damage_mask(self) -> np.ndarray | None:
        damage = self.canvas.damage.astype(bool)
        return damage if damage.any() else None
