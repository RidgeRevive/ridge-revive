"""A bounded scientific radial readout with a genuine unavailable state."""
from math import isfinite
from numbers import Real

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QBrush, QConicalGradient, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from src.app.theme import COLORS, LAYOUT, SPACE, TYPE, color, font
from src.app.text import TEXT


class RadialGauge(QWidget):
    """Render a real bounded value or an em dash, preserving None as unavailable."""

    def __init__(self, title: str = TEXT["quality_score"], *, minimum: float = 0.0,
                 maximum: float = 100.0, compact: bool = False, tile: bool = False,
                 parent: QWidget | None = None):
        super().__init__(parent)
        for bound in (minimum, maximum):
            if isinstance(bound, bool) or not isinstance(bound, Real):
                raise TypeError("Gauge bounds must be real numbers")
            if not isfinite(bound):
                raise ValueError("Gauge bounds must be finite")
        if maximum <= minimum:
            raise ValueError("Gauge maximum must exceed minimum")
        self.title = title
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.value: float | None = None
        self.status_text = ""
        self.unit = ""
        self.compact = compact
        self.tile = tile
        if tile:
            self.setMinimumSize(0, 72)
        else:
            self.setMinimumSize(174, 60 if compact else 114)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setAccessibleName(title)
        self.set_value(None)

    def sizeHint(self) -> QSize:
        return QSize(230, self.minimumHeight())

    def set_value(self, value: float | None) -> None:
        """Accept finite in-range values, including zero; reject invalid input."""
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError("Gauge value must be a real number or None")
            if not isfinite(value) or not self.minimum <= value <= self.maximum:
                raise ValueError("Gauge value is outside its finite bounds")
        self.value = None if value is None else float(value)
        self._update_description()
        self.update()

    def set_status(self, text: str) -> None:
        self.status_text = text
        self.setToolTip(self.title+" · "+text)
        self._update_description()
        self.update()

    def _update_description(self) -> None:
        value = TEXT["metric_unavailable"] if self.value is None else (
            f"{self.value:g}{self.unit} / {self.maximum:g}{self.unit}")
        self.setAccessibleDescription(value + (" · " + self.status_text if self.status_text else ""))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.tile:
            self._paint_tile(painter)
            return
        if self.compact:
            self._paint_compact(painter)
            return
        radius = max(28.0, min(52.0, self.width() / 2 - 18, (self.height() - 36) / 2))
        cx = self.width() / 2
        cy = (self.height() - (radius*2 + 32))/2 + radius
        ring = QRectF(cx - radius, cy - radius, radius * 2, radius * 2)
        painter.setPen(QPen(color(COLORS.blue, 13), 8))
        painter.drawArc(ring.adjusted(2, 2, -2, -2), 225 * 16, -270 * 16)
        painter.setPen(QPen(color(COLORS.muted, 52), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(ring, 225 * 16, -270 * 16)
        if self.value is not None:
            fraction = (self.value - self.minimum) / (self.maximum - self.minimum)
            painter.setPen(QPen(color(COLORS.blue), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(ring, 225 * 16, round(-270 * 16 * fraction))
        painter.setPen(color(COLORS.text))
        painter.setFont(font(28, bold=True, mono=True))
        value_rect = QRectF(cx - radius, cy - 29, radius * 2, 50)
        painter.drawText(value_rect, Qt.AlignmentFlag.AlignCenter,
                         "—" if self.value is None else f"{self.value:g}")
        painter.setFont(font(TYPE.small, tracking=0.6))
        painter.setPen(color(COLORS.text_secondary))
        painter.drawText(QRectF(0, cy + 18, self.width(), 20), Qt.AlignmentFlag.AlignCenter,
                         TEXT["pending_short"] if self.value is None else f"/ {self.maximum:g}")
        painter.setFont(font(TYPE.caption))
        painter.setPen(color(COLORS.muted))
        painter.drawText(QRectF(0, cy + radius + 8, self.width(), 20),
                         Qt.AlignmentFlag.AlignCenter, self.title)

    def _paint_tile(self, painter: QPainter) -> None:
        painter.setPen(QPen(color(COLORS.border), 1))
        painter.setBrush(color(COLORS.canvas))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 8, 8)
        painter.setPen(color(COLORS.text))
        painter.setFont(font(24, bold=True, mono=True))
        painter.drawText(QRectF(12, 6, self.width()-24, 30),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                         "—" if self.value is None else f"{self.value:g}")
        painter.setFont(font(12))
        painter.setPen(color(COLORS.text_secondary))
        title_flags = (Qt.AlignmentFlag.AlignLeft.value | Qt.AlignmentFlag.AlignTop.value
                       | Qt.TextFlag.TextWordWrap.value)
        painter.drawText(QRectF(12, 38, self.width()-24, self.height()-44),
                         title_flags, self.title)

    def _paint_compact(self, painter: QPainter) -> None:
        """A gradient ring with the value inside, matching the analysis reference."""
        size = min(LAYOUT.gauge_ring_size, self.height()-6, self.width()/2)
        ring = QRectF(2, (self.height()-size)/2, size, size)
        track = ring.adjusted(LAYOUT.gauge_ring_width/2, LAYOUT.gauge_ring_width/2,
                              -LAYOUT.gauge_ring_width/2, -LAYOUT.gauge_ring_width/2)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color(COLORS.secondary), LAYOUT.gauge_ring_width,
                            Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(track, 90*16, -360*16)
        if self.value is not None:
            fraction = (self.value-self.minimum)/(self.maximum-self.minimum)
            gradient = QConicalGradient(track.center(), 90)
            gradient.setColorAt(0, color(COLORS.accent))
            gradient.setColorAt(.45, color(COLORS.blue))
            gradient.setColorAt(1, color(COLORS.violet))
            painter.setPen(QPen(QBrush(gradient), LAYOUT.gauge_ring_width,
                                Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(track, 90*16, round(-360*16*fraction))
        painter.setFont(font(13, bold=True, mono=True))
        painter.setPen(color(COLORS.text))
        painter.drawText(ring, Qt.AlignmentFlag.AlignCenter,
                         "—" if self.value is None else
                         f"{self.value:.1f}".rstrip("0").rstrip(".")+self.unit)

        left = ring.right()+SPACE.md
        text_width = max(0, self.width()-left)
        painter.setFont(font(TYPE.caption, bold=True))
        painter.setPen(color(COLORS.text))
        title = painter.fontMetrics().elidedText(self.title, Qt.TextElideMode.ElideRight, text_width)
        painter.drawText(QRectF(left, 8, text_width, 18), Qt.AlignmentFlag.AlignVCenter, title)
        if self.status_text:
            painter.setFont(font(TYPE.small))
            painter.setPen(color(COLORS.text_secondary))
            status = painter.fontMetrics().elidedText(self.status_text, Qt.TextElideMode.ElideRight,
                                                      text_width)
            painter.drawText(QRectF(left, 26, text_width, 16), Qt.AlignmentFlag.AlignVCenter, status)
