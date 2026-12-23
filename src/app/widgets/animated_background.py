"""Evidence-board backdrop with fingerprint motifs at predetermined alternating locations."""
from math import ceil
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QBrush, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient, QRegion,
)
from PySide6.QtWidgets import QWidget
from src.app.motion import MotionClock, background_frame
from src.app.theme import COLORS, DEPTH, color
from src.app.widgets.animated_logo import FingerprintGeometry


def paint_stage(painter: QPainter, rect: QRectF, *, grid: bool = True) -> None:
    """The evidence-board backdrop: deep navy, a soft centre glow and a faint grid."""
    painter.save()
    vertical = QLinearGradient(rect.topLeft(), rect.bottomLeft())
    vertical.setColorAt(0, color(COLORS.stage))
    vertical.setColorAt(1, color(COLORS.stage_deep))
    painter.fillRect(rect, QBrush(vertical))
    glow = QRadialGradient(QPointF(rect.left()+rect.width()*.62, rect.top()+rect.height()*.38),
                           max(rect.width(), rect.height())*.62)
    glow.setColorAt(0, color(COLORS.stage_glow, 150))
    glow.setColorAt(1, color(COLORS.stage_glow, 0))
    painter.fillRect(rect, QBrush(glow))
    if grid:
        step = DEPTH.grid_spacing
        painter.setPen(QPen(color(COLORS.grid_line, DEPTH.grid_alpha), 1))
        x = rect.left() + step/2
        while x < rect.right():
            painter.drawLine(QPointF(round(x)+.5, rect.top()), QPointF(round(x)+.5, rect.bottom()))
            x += step
        y = rect.top() + step/2
        while y < rect.bottom():
            painter.drawLine(QPointF(rect.left(), round(y)+.5), QPointF(rect.right(), round(y)+.5))
            y += step
        # Sparse, fixed specks read as dust on the board.
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color(COLORS.grid_line, 34))
        for index in range(70):
            px = rect.left() + (index*7919 % 1000)/1000*rect.width()
            py = rect.top() + (index*104729 % 997)/997*rect.height()
            painter.drawEllipse(QPointF(px, py), .9, .9)
    painter.restore()


class AnimatedBackground(QWidget):
    def __init__(self, clock: MotionClock, geometry: FingerprintGeometry, *,
                 navy: bool = False, parent: QWidget | None = None):
        super().__init__(parent)
        self.clock, self.geometry, self.navy = clock, geometry, navy
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.dirty_region = QRegion()
        self._buffer = QPixmap()
        self._base_buffer = QPixmap()
        self._base_key = None
        clock.tick.connect(self._tick)

    def placements(self) -> tuple[tuple[QRectF, float], ...]:
        w, h = self.width(), self.height()
        if self.navy:
            return ((QRectF(-34, h - 230, 180, 210), -18),
                    (QRectF(w - 100, h - 360, 145, 160), 20))
        return ((QRectF(w - 195, -55, 230, 250), 18),
                (QRectF(-70, h - 185, 205, 230), -22),
                (QRectF(w - 125, h - 205, 205, 225), 12),
                (QRectF(28, -90, 200, 220), -12),
                (QRectF(w*.42, -110, 190, 210), 10),
                (QRectF(-85, h*.38, 190, 215), -8),
                (QRectF(w - 90, h*.40, 185, 210), 15),
                (QRectF(w*.55, h - 150, 200, 220), -16))

    def motif_count(self) -> int:
        return 2 if self.navy else len(self.placements())//2

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.dirty_region = QRegion()
        for rect, _ in self.placements():
            # Rotation and stroke padding, conservatively covering old marks.
            self.dirty_region |= QRegion(rect.adjusted(-60, -60, 60, 60).toAlignedRect())
        self.dirty_region &= QRegion(self.rect())
        self._render(self.clock.milliseconds)

    def _tick(self, milliseconds: float) -> None:
        if self.isVisible():
            self._render(milliseconds)
            self.update(self.dirty_region)

    def _render(self, time: float) -> None:
        # One backing surface per background. Repaint only edge regions in it;
        # transparent child widgets can then reuse the same rendered frame.
        ratio = self.devicePixelRatioF()
        required = QSize(ceil(self.width()*ratio), ceil(self.height()*ratio))
        ink = color(COLORS.navy if self.navy else COLORS.stage)
        key = (self.width(), self.height(), ratio, self.navy)
        if self._base_key != key:
            self._base_buffer = QPixmap(required)
            self._base_buffer.setDevicePixelRatio(ratio)
            self._base_buffer.fill(ink)
            base = QPainter(self._base_buffer)
            base.setRenderHint(QPainter.RenderHint.Antialiasing)
            if not self.navy:
                paint_stage(base, QRectF(self.rect()))
            base.end()
            self._buffer = self._base_buffer.copy()
            self._base_key = key
        painter = QPainter(self._buffer)
        painter.setClipRegion(self.dirty_region)
        painter.drawPixmap(0, 0, self._base_buffer)
        placements = self.placements()
        # Each motif alternates between two fixed slots while invisible.
        count = self.motif_count()
        for index in range(count):
            shifted = time + index * (7200/count + 400)
            cycle = int(shifted // 7200)
            slot = index if self.navy else index * 2 + cycle % 2
            rect, angle = placements[slot]
            frame = background_frame(shifted)
            static = self.clock.reduced
            painter.save()
            painter.translate(rect.center())
            painter.rotate(angle)
            self.geometry.paint(
                painter, QRectF(-rect.width()/2, -rect.height()/2, rect.width(), rect.height()),
                draw=1, tint=.35,
                opacity=DEPTH.background_static_opacity if static else
                        DEPTH.background_fingerprint_opacity*frame.fade,
                base=False, fragment_time=None if static else time,
            )
            painter.restore()
        painter.end()

    def paintEvent(self, event):
        if self._buffer.isNull():
            self._render(self.clock.milliseconds)
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._buffer)
