"""Low-opacity edge decorations with predetermined alternating locations."""
from math import ceil
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QBrush, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient, QRegion,
)
from PySide6.QtWidgets import QWidget
from src.app.motion import MotionClock, background_frame
from src.app.theme import COLORS, DEPTH, color
from src.app.widgets.animated_logo import FingerprintGeometry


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
        ink = color(COLORS.navy if self.navy else COLORS.background)
        key = (self.width(), self.height(), ratio, self.navy)
        if self._base_key != key:
            self._base_buffer = QPixmap(required)
            self._base_buffer.setDevicePixelRatio(ratio)
            self._base_buffer.fill(ink)
            base = QPainter(self._base_buffer)
            base.setRenderHint(QPainter.RenderHint.Antialiasing)
            if not self.navy:
                glow = QRadialGradient(QPointF(self.width()*.82, -self.height()*.05),
                                       max(self.width(), self.height())*.55)
                glow.setColorAt(0, color(COLORS.glow_cyan, 70))
                glow.setColorAt(.5, color(COLORS.glow_violet, 34))
                glow.setColorAt(1, color(COLORS.background, 0))
                base.fillRect(QRectF(self.rect()), QBrush(glow))
                sweep = QLinearGradient(QPointF(0, 0), QPointF(self.width(), 0))
                sweep.setColorAt(0, color(COLORS.glow_cyan, 120))
                sweep.setColorAt(1, color(COLORS.glow_violet, 120))
            base.setBrush(Qt.BrushStyle.NoBrush)
            for offset in (0, 18, 36, 54):
                path = QPainterPath()
                path.moveTo(-90+offset, self.height()*.08)
                path.cubicTo(self.width()*.18+offset, -self.height()*.35,
                             self.width()*.45+offset, self.height()*1.32,
                             self.width()+90+offset, self.height()*.65)
                base.setPen(QPen(color(COLORS.light_rim, 30), 7) if self.navy
                            else QPen(QBrush(sweep), 7))
                base.drawPath(path)
                base.setPen(QPen(color(COLORS.surface_border, 20 if self.navy else 70), 1))
                base.drawPath(path)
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
