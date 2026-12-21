"""Hand-drawn synthetic line textures for manual DamageType selection."""
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QAbstractButton, QSizePolicy

from src.common.contracts import DamageType
from src.app.text import DAMAGE_LABELS, TEXT
from src.app.theme import COLORS, LAYOUT, TYPE, color, font


def paint_texture(painter: QPainter, rect: QRectF, damage: DamageType) -> None:
    """Illustrative geometry only; never process or sample the user's image."""
    painter.save()
    painter.setClipRect(rect)
    painter.translate(rect.topLeft())
    painter.scale(rect.width()/100, rect.height()/44)
    painter.fillRect(QRectF(0, 0, 100, 44), color(COLORS.canvas))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    for row in range(-1, 10):
        y = row*6
        path = QPainterPath(QPointF(-4, y+2))
        path.cubicTo(24, y-10, 65, y+13, 104, y-2)
        if damage == DamageType.BLUR:
            painter.setPen(QPen(color(COLORS.navy, 35), 4))
            painter.drawPath(path)
        alpha = 65 if damage == DamageType.LOW_CONTRAST else 115 if damage == DamageType.BLUR else 210
        painter.setPen(QPen(color(COLORS.navy, alpha), 1.2))
        painter.drawPath(path)
    if damage == DamageType.NOISE:
        painter.setPen(Qt.PenStyle.NoPen)
        for index in range(38):
            painter.setBrush(color(COLORS.navy if index % 3 else COLORS.panel, 220))
            painter.drawEllipse(QPointF((index*37+11) % 100, (index*19+7) % 44), 1.2, 1.2)
    elif damage == DamageType.SCRATCH:
        painter.setPen(QPen(color(COLORS.canvas), 6))
        painter.drawLine(QPointF(65, -4), QPointF(41, 48))
        painter.setPen(QPen(color(COLORS.surface_border), .7))
        painter.drawLine(QPointF(68, -4), QPointF(44, 48))
    elif damage == DamageType.PARTIAL_MISSING:
        painter.fillRect(QRectF(55, 15, 45, 29), color(COLORS.secondary))
        painter.setPen(QPen(color(COLORS.muted), .8, Qt.PenStyle.DashLine))
        painter.drawRect(QRectF(55, 15, 48, 32))
    painter.restore()


class DamageSampleButton(QAbstractButton):
    focus_step = Signal(int)

    def __init__(self, damage: DamageType, parent=None):
        super().__init__(parent)
        self.damage_type = damage
        self.grid_columns = 6
        self.setText(DAMAGE_LABELS[damage.value])
        self.setAccessibleName(self.text())
        self.setAccessibleDescription(TEXT["texture_help"]+" · "+TEXT["damage_gallery_help"])
        self.setToolTip(self.text()+" · "+TEXT["texture_help"])
        self.setCheckable(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumWidth(LAYOUT.console_sample_width)
        self.setFixedHeight(LAYOUT.console_sample_height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(LAYOUT.console_sample_width+8, self.height())

    def set_compact(self, compact: bool, *, columns: int) -> None:
        self.grid_columns = columns
        self.setFixedHeight(LAYOUT.console_compact_sample_height if compact else LAYOUT.console_sample_height)

    def enterEvent(self, event):
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.update()
        super().leaveEvent(event)

    def keyPressEvent(self, event):
        if not self.isEnabled():
            event.accept()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
            event.accept()
        elif event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Left):
            self.focus_step.emit(-1 if event.key() == Qt.Key.Key_Left else 1)
            event.accept()
        elif event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
            self.focus_step.emit(-self.grid_columns if event.key() == Qt.Key.Key_Up else self.grid_columns)
            event.accept()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(2, 2, -2, -3)
        enabled = self.isEnabled()
        hovered = self.underMouse() and enabled
        pressed = self.isDown() and enabled
        selected = self.isChecked()
        bottom = COLORS.panel_bottom
        if selected or hovered:
            bottom = COLORS.hover_surface
        if pressed:
            bottom = COLORS.pressed
        if not enabled:
            bottom = COLORS.disabled_surface
        gradient = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        gradient.setColorAt(0, color(COLORS.panel_top))
        gradient.setColorAt(1, color(bottom))
        painter.setBrush(QBrush(gradient))
        ink = COLORS.blue if selected or hovered else COLORS.surface_border
        if not enabled:
            ink = COLORS.border
        painter.setPen(QPen(color(ink), LAYOUT.focus_width if selected else 1))
        painter.drawRoundedRect(rect, LAYOUT.console_sample_radius, LAYOUT.console_sample_radius)
        painter.save()
        if not enabled:
            painter.setOpacity(.42)
        painter.translate(0, 1 if pressed else 0)
        texture_height = self.height()-46
        paint_texture(painter, QRectF(9, 9, self.width()-18, texture_height), self.damage_type)
        painter.setOpacity(1)
        painter.setFont(font(TYPE.small, bold=selected))
        painter.setPen(color(COLORS.disabled if not enabled else COLORS.blue if selected else COLORS.text))
        painter.drawText(QRectF(3, self.height()-30, self.width()-6, 20),
                         Qt.AlignmentFlag.AlignCenter, self.text())
        painter.restore()
        if selected:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color(COLORS.blue if enabled else COLORS.disabled))
            painter.drawEllipse(QPointF(self.width()/2, self.height()-9), 2, 2)
        if self.hasFocus() and enabled:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(color(COLORS.focus), LAYOUT.icon_stroke, Qt.PenStyle.DashLine))
            painter.drawRoundedRect(rect.adjusted(3, 3, -3, -3),
                                    LAYOUT.console_sample_radius-2, LAYOUT.console_sample_radius-2)
