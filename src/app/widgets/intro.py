"""A short crime-scene opening: tape is stretched across the board, then pulled away.

The intro is purely decorative. It covers the screen while the main window
builds, shows the window underneath near its end and closes itself.
"""
from math import ceil
from typing import Callable

from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QFontMetricsF, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QWidget

from src.app.motion import smooth
from src.app.text import TEXT
from src.app.theme import COLORS, TYPE, color, display_font, font, typewriter_font
from src.app.widgets.animated_background import paint_stage
from src.app.widgets.animated_logo import FingerprintGeometry
from src.app.widgets.brand import WORDMARK_LEAD, WORDMARK_REST

TAPE_TEXT = "CRIME SCENE  ·  DO NOT CROSS  ·  EVIDENCE  ·  "
INTRO_MS = 2300.0
REVEAL_AT_MS = 1500.0
EXIT_START_MS = 1650.0
# (vertical position as a fraction of height, angle, entry direction, start delay)
TAPES = ((.70, -7.0, -1, 120.0), (.30, 5.0, 1, 300.0))


def tape_progress(milliseconds: float, delay: float) -> tuple[float, float]:
    """Entry (0 to 1) and exit (0 to 1) for one strip of tape."""
    enter = smooth((milliseconds-delay)/420.0)
    leave = smooth((milliseconds-EXIT_START_MS-delay*.4)/520.0)
    return enter, leave


def backdrop_opacity(milliseconds: float) -> float:
    rise = smooth(milliseconds/180.0)
    fall = smooth((milliseconds-EXIT_START_MS-120)/480.0)
    return rise*(1-fall)


class CrimeSceneIntro(QWidget):
    def __init__(self, geometry: FingerprintGeometry, on_reveal: Callable[[], None],
                 on_finished: Callable[[], None] | None = None):
        super().__init__(None, Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setCursor(Qt.CursorShape.BusyCursor)
        self.setAccessibleName("RidgeRevive")
        self.geometry_cache = geometry
        self._on_reveal, self._on_finished = on_reveal, on_finished
        self._revealed = False
        self._finished = False
        self._stage = QPixmap()
        self._clock = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._advance)

    def start(self) -> None:
        self._clock.start()
        self._timer.start()
        self.show()
        self.raise_()

    @property
    def milliseconds(self) -> float:
        return float(self._clock.elapsed()) if self._clock.isValid() else 0.0

    def _advance(self) -> None:
        now = self.milliseconds
        if not self._revealed and now >= REVEAL_AT_MS:
            self._reveal()
        if now >= INTRO_MS:
            self.finish()
            return
        self.update()

    def _reveal(self) -> None:
        self._revealed = True
        self._on_reveal()
        self.raise_()

    def finish(self) -> None:
        """End at once; a click or key skips the rest of the opening."""
        if self._finished:
            return
        self._finished = True
        self._timer.stop()
        if not self._revealed:
            self._reveal()
        self.close()
        if self._on_finished is not None:
            self._on_finished()

    def mousePressEvent(self, event):
        self.finish()

    def keyPressEvent(self, event):
        self.finish()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        ratio = self.devicePixelRatioF()
        self._stage = QPixmap(ceil(self.width()*ratio), ceil(self.height()*ratio))
        self._stage.setDevicePixelRatio(ratio)
        painter = QPainter(self._stage)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        paint_stage(painter, QRectF(self.rect()))
        painter.end()

    def paintEvent(self, event):
        now = self.milliseconds
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(self.rect(), Qt.GlobalColor.transparent)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        backdrop = backdrop_opacity(now)
        if backdrop > 0:
            painter.setOpacity(backdrop)
            painter.drawPixmap(0, 0, self._stage)
            self._paint_brand(painter, now, backdrop)
        painter.setOpacity(1)
        for fraction, angle, direction, delay in TAPES:
            self._paint_tape(painter, now, fraction, angle, direction, delay)

    def _paint_brand(self, painter: QPainter, now: float, opacity: float) -> None:
        w, h = self.width(), self.height()
        side = min(w, h)*.46
        print_rect = QRectF(w*.70-side/2, h*.5-side/2, side, side)
        painter.save()
        self.geometry_cache.paint(painter, print_rect, draw=smooth(now/1300.0), tint=.35,
                                  opacity=opacity*.9, base=False)
        painter.restore()

        word = WORDMARK_LEAD+WORDMARK_REST
        typed = min(len(word), max(0, int((now-260)/85)))
        title = display_font(max(48, round(h*.11)), tracking=1.5)
        metrics = QFontMetricsF(title)
        left, baseline = w*.12, h*.47
        painter.setOpacity(opacity)
        painter.setPen(Qt.PenStyle.NoPen)
        x = left
        for part, ink in ((word[:min(typed, len(WORDMARK_LEAD))], COLORS.on_stage),
                          (word[len(WORDMARK_LEAD):typed], COLORS.brand_cyan)):
            if part:
                path = QPainterPath()
                path.addText(QPointF(x, baseline), title, part)
                painter.setBrush(color(ink))
                painter.drawPath(path)
                x += metrics.horizontalAdvance(part)
        if typed < len(word) or int(now/260) % 2 == 0:
            cap = metrics.capHeight()
            painter.setBrush(color(COLORS.cursor))
            painter.drawRect(QRectF(x+8, baseline-cap-4, max(4, title.pixelSize()*.06), cap+10))
        subtitle = font(max(TYPE.subheading, round(h*.028)), bold=True, tracking=2.4)
        painter.setFont(subtitle)
        painter.setPen(color(COLORS.on_stage_muted))
        painter.setOpacity(opacity*smooth((now-700)/400.0))
        painter.drawText(QPointF(left+4, baseline+QFontMetricsF(subtitle).height()*1.6),
                         TEXT["brand_tagline"])

    def _paint_tape(self, painter: QPainter, now: float, fraction: float, angle: float,
                    direction: int, delay: float) -> None:
        enter, leave = tape_progress(now, delay)
        if enter <= 0 or leave >= 1:
            return
        w, h = self.width(), self.height()
        length = (w*w + h*h) ** .5 * 1.3
        thickness = max(34.0, h*.058)
        # Slides in along its own axis from one side and flies out the other.
        travel = (1-enter)*length*direction - leave*length*direction
        painter.save()
        painter.translate(w/2, h*fraction)
        painter.rotate(angle)
        painter.translate(travel, 0)
        band = QRectF(-length/2, -thickness/2, length, thickness)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color("#000000", 70))
        painter.drawRect(band.translated(0, 6))
        painter.setBrush(color(COLORS.tape))
        painter.drawRect(band)
        painter.setBrush(color("#FFFFFF", 45))
        painter.drawRect(QRectF(band.left(), band.top(), band.width(), thickness*.16))
        ink = typewriter_font(round(thickness*.46), tracking=round(thickness*.12))
        metrics = QFontMetricsF(ink)
        period = metrics.horizontalAdvance(TAPE_TEXT)
        scroll = (now*.12*direction) % period
        painter.setFont(ink)
        painter.setPen(color(COLORS.tape_ink))
        painter.setClipRect(band)
        x = band.left() - period + scroll
        text_baseline = (metrics.ascent()-metrics.descent())/2
        while x < band.right():
            painter.drawText(QPointF(x, text_baseline), TAPE_TEXT)
            x += period
        painter.restore()
