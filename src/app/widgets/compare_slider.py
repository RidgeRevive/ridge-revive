"""Before/after wipe: one image area, the original left of a draggable divider, the restored right."""
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from src.app.text import TEXT
from src.app.theme import COLORS, TYPE, color, font

HANDLE_RADIUS = 14
KEY_STEP = 0.05


def _qimage(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb, np.uint8)
    height, width, _ = rgb.shape
    return QImage(rgb.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()


class CompareSlider(QWidget):
    """Drag (or use the arrow keys) to move the divider; both images share one fit and one pixel grid."""

    position_changed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._before = QImage()
        self._after = QImage()
        self._position = 0.5
        self._dragging = False
        self.setMinimumSize(200, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName(TEXT["slider_title"])
        self.setAccessibleDescription(TEXT["slider_help"])
        self.setToolTip(TEXT["slider_help"])

    # Data ------------------------------------------------------------------
    def set_images(self, before: np.ndarray | None, after: np.ndarray | None) -> None:
        if before is None or after is None:
            self._before = QImage()
            self._after = QImage()
        else:
            if before.shape != after.shape:
                raise ValueError("before and after must have the same shape")
            self._before, self._after = _qimage(before), _qimage(after)
        self.update()

    @property
    def has_images(self) -> bool:
        return not self._before.isNull()

    @property
    def position(self) -> float:
        """Divider position as a fraction of the image width (0 = all restored, 1 = all original)."""
        return self._position

    def set_position(self, value: float) -> None:
        value = min(1.0, max(0.0, float(value)))
        if value != self._position:
            self._position = value
            self.position_changed.emit(value)
            self.update()

    # Geometry --------------------------------------------------------------
    def image_rect(self) -> QRectF:
        area = QRectF(0, 30, self.width(), self.height() - 30).adjusted(8, 8, -8, -8)
        if self._before.isNull() or area.width() <= 0 or area.height() <= 0:
            return QRectF()
        scale = min(area.width() / self._before.width(), area.height() / self._before.height())
        width, height = self._before.width() * scale, self._before.height() * scale
        return QRectF(area.center().x() - width / 2, area.center().y() - height / 2, width, height)

    def _position_at(self, x: float) -> float:
        rect = self.image_rect()
        return 0.5 if rect.width() <= 0 else (x - rect.left()) / rect.width()

    # Input -----------------------------------------------------------------
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.has_images:
            self._dragging = True
            self.set_position(self._position_at(event.position().x()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        rect = self.image_rect()
        if self._dragging:
            self.set_position(self._position_at(event.position().x()))
        elif rect.contains(event.position()):
            self.setCursor(Qt.CursorShape.SplitHCursor)
        else:
            self.unsetCursor()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._dragging = False
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        steps = {Qt.Key.Key_Left: -KEY_STEP, Qt.Key.Key_Right: KEY_STEP}
        if event.key() in steps and self.has_images:
            self.set_position(self._position + steps[event.key()])
            event.accept()
            return
        if event.key() == Qt.Key.Key_Home:
            self.set_position(0.5)
            event.accept()
            return
        super().keyPressEvent(event)

    # Painting --------------------------------------------------------------
    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(font(TYPE.body, bold=True))
        painter.setPen(color(COLORS.text))
        title = QRectF(0, 0, self.width(), 24)
        painter.drawText(title, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, TEXT["slider_before"])
        painter.drawText(title, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, TEXT["slider_after"])
        frame = QRectF(0, 30, self.width(), self.height() - 30)
        painter.setBrush(color(COLORS.canvas))
        painter.setPen(QPen(color(COLORS.surface_border), 1))
        painter.drawRoundedRect(frame.adjusted(.5, .5, -.5, -.5), 12, 12)
        rect = self.image_rect()
        if rect.isEmpty():
            return
        # Fingerprint pixels stay crisp: no smoothing when magnified.
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, rect.width() < self._before.width())
        split = rect.left() + rect.width() * self._position
        painter.save()
        painter.setClipRect(QRectF(split, rect.top(), rect.right() - split, rect.height()))
        painter.drawImage(rect, self._after)
        painter.restore()
        painter.save()
        painter.setClipRect(QRectF(rect.left(), rect.top(), split - rect.left(), rect.height()))
        painter.drawImage(rect, self._before)
        painter.restore()
        # Divider and handle.
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(color(COLORS.panel), 4))
        painter.drawLine(QPointF(split, rect.top()), QPointF(split, rect.bottom()))
        painter.setPen(QPen(color(COLORS.blue), 2))
        painter.drawLine(QPointF(split, rect.top()), QPointF(split, rect.bottom()))
        centre = QPointF(split, rect.center().y())
        painter.setBrush(color(COLORS.blue))
        painter.setPen(QPen(color(COLORS.panel), 2))
        painter.drawEllipse(centre, HANDLE_RADIUS, HANDLE_RADIUS)
        painter.setPen(QPen(color(COLORS.on_primary), 2))
        for direction in (-1, 1):
            arrow = QPainterPath()
            tip = centre + QPointF(direction * 8, 0)
            arrow.moveTo(tip + QPointF(-direction * 4, -4))
            arrow.lineTo(tip)
            arrow.lineTo(tip + QPointF(-direction * 4, 4))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(arrow)
        if self.hasFocus():
            painter.setPen(QPen(color(COLORS.focus), 2, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(frame.adjusted(2, 2, -2, -2), 10, 10)
        painter.end()
