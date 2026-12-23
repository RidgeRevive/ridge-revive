"""Header brand: the animated menu emblem on its disc and a typewriter wordmark."""
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QBrush, QFontMetricsF, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from src.app.motion import MotionClock
from src.app.text import TEXT
from src.app.theme import COLORS, DEPTH, LAYOUT, TYPE, color, display_font, font
from src.app.widgets.animated_logo import AnimatedLogo, FingerprintGeometry


def paint_emblem_disc(painter: QPainter, circle: QRectF, *, active: bool = False,
                      pressed: bool = False) -> None:
    """A dark glass disc with a cyan-to-violet ring that brightens when active."""
    painter.setPen(Qt.PenStyle.NoPen)
    if active:
        for spread in (6, 4, 2):
            painter.setBrush(color(COLORS.brand_cyan, 14))
            painter.drawEllipse(circle.adjusted(-spread, -spread, spread, spread))
    gradient = QLinearGradient(circle.topLeft(), circle.bottomRight())
    gradient.setColorAt(0, color(COLORS.glass_pressed if pressed else COLORS.glass_hover))
    gradient.setColorAt(1, color(COLORS.stage_deep))
    painter.setBrush(QBrush(gradient))
    ring = QLinearGradient(circle.topLeft(), circle.bottomRight())
    ring.setColorAt(0, color(COLORS.brand_cyan, 255 if active else 190))
    ring.setColorAt(1, color(COLORS.violet, 255 if active else 190))
    painter.setPen(QPen(QBrush(ring), 2 if active else 1.5))
    painter.drawEllipse(circle)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(color(COLORS.grid_line, 28), 1))
    painter.drawEllipse(circle.adjusted(4, 4, -4, -4))


class BrandEmblem(QWidget):
    """The same animated emblem and disc as the menu hub, without the caption."""

    def __init__(self, clock: MotionClock, geometry: FingerprintGeometry, *, size: int = 56,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(size, size + DEPTH.shadow_offset_y)
        self.logo = AnimatedLogo(clock, geometry, self)
        inner = round(size*.72)
        self.logo.setFixedSize(inner, inner)
        self.logo.move((size-inner)//2, (size-inner)//2)
        self.logo.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setToolTip(TEXT["brand_help"])
        self.setAccessibleName(TEXT["brand_help"])

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        side = self.width()
        paint_emblem_disc(painter, QRectF(1.5, 1.5, side-3, side-3))


class ReadyBadge(QWidget):
    """A soft status pill with a green dot, matching the reference header."""

    def __init__(self, text: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.text = text
        self.setFixedHeight(30)
        self.setAccessibleName(text)

    def sizeHint(self) -> QSize:
        metrics = QFontMetricsF(font(TYPE.caption, bold=True))
        return QSize(round(metrics.horizontalAdvance(self.text))+44, 30)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        body = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        painter.setBrush(color(COLORS.panel))
        painter.setPen(QPen(color(COLORS.surface_border), 1))
        painter.drawRoundedRect(body, body.height()/2, body.height()/2)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color(COLORS.success, 60))
        painter.drawEllipse(QPointF(17, body.center().y()), 6.5, 6.5)
        painter.setBrush(color(COLORS.success))
        painter.drawEllipse(QPointF(17, body.center().y()), 3.5, 3.5)
        painter.setFont(font(TYPE.caption, bold=True))
        painter.setPen(color(COLORS.text))
        painter.drawText(QRectF(28, 0, body.width()-34, body.height()),
                         Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text)


class GradientTitle(QWidget):
    """A page heading whose leading brand word carries the blue-to-violet gradient."""

    def __init__(self, lead: str, rest: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.lead, self.rest = lead, rest
        self._dense = False
        self.setSizePolicy(self.sizePolicy().Policy.Preferred, self.sizePolicy().Policy.Fixed)

    def text(self) -> str:
        return self.lead+self.rest

    def setText(self, value: str) -> None:
        """Plain headings replace the gradient lead with a single light run."""
        if self.text() == value:
            return
        self.lead, self.rest = value, ""
        self.updateGeometry()
        self.update()

    def set_dense(self, dense: bool) -> None:
        if self._dense != bool(dense):
            self._dense = bool(dense)
            self.updateGeometry()
            self.update()

    def _font(self):
        return font(TYPE.heading-6 if self._dense else TYPE.heading-4, bold=True, tracking=-.4)

    def sizeHint(self) -> QSize:
        metrics = QFontMetricsF(self._font())
        width = metrics.horizontalAdvance(self.lead+self.rest)
        return QSize(round(width)+2, round(metrics.height()))

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        ink = self._font()
        metrics = QFontMetricsF(ink)
        baseline = metrics.ascent()
        painter.setPen(Qt.PenStyle.NoPen)
        path = QPainterPath()
        path.addText(QPointF(0, baseline), ink, self.lead)
        if self.rest:
            gradient = QLinearGradient(QPointF(0, 0), QPointF(metrics.horizontalAdvance(self.lead), 0))
            gradient.setColorAt(0, color(COLORS.brand_cyan))
            gradient.setColorAt(1, color(COLORS.glow_violet))
            painter.setBrush(QBrush(gradient))
        else:
            painter.setBrush(color(COLORS.on_stage))
        painter.drawPath(path)
        if self.rest:
            painter.setPen(color(COLORS.on_stage))
            painter.setFont(ink)
            painter.drawText(QPointF(metrics.horizontalAdvance(self.lead), baseline), self.rest)


WORDMARK_LEAD = "RIDGE"
WORDMARK_REST = "REVIVE"
TYPE_STEP_MS = 120.0
DELETE_STEP_MS = 65.0
TYPED_HOLD_MS = 2600.0
EMPTY_HOLD_MS = 650.0
CURSOR_BLINK_MS = 1060.0


def typewriter_state(milliseconds: float, length: int) -> tuple[int, bool]:
    """Characters shown and cursor visibility for a type, hold, delete, pause loop."""
    typing = length*TYPE_STEP_MS
    deleting = length*DELETE_STEP_MS
    cycle = typing + TYPED_HOLD_MS + deleting + EMPTY_HOLD_MS
    phase = milliseconds % cycle
    blink = (milliseconds % CURSOR_BLINK_MS) < CURSOR_BLINK_MS*.55
    if phase < typing:
        return min(length, int(phase//TYPE_STEP_MS) + 1), True
    phase -= typing
    if phase < TYPED_HOLD_MS:
        return length, blink
    phase -= TYPED_HOLD_MS
    if phase < deleting:
        return max(0, length - int(phase//DELETE_STEP_MS) - 1), True
    return 0, blink


class Wordmark(QWidget):
    """'RIDGE' in white and 'REVIVE' in cyan, typed and erased behind a yellow cursor."""

    def __init__(self, clock: MotionClock | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self._dense = False
        self.clock = clock
        self._state = (len(WORDMARK_LEAD+WORDMARK_REST), True)
        self.setAccessibleName("RidgeRevive")
        self.setToolTip("RidgeRevive · " + TEXT["brand_tagline"])
        self.setSizePolicy(self.sizePolicy().Policy.Fixed, self.sizePolicy().Policy.Fixed)
        if clock is not None:
            clock.tick.connect(self._tick)
            clock.reduced_changed.connect(lambda _: self._tick(clock.milliseconds))

    def visible_text(self) -> str:
        return (WORDMARK_LEAD+WORDMARK_REST)[:self._state[0]]

    def _tick(self, milliseconds: float) -> None:
        full = len(WORDMARK_LEAD+WORDMARK_REST)
        state = (full, True) if self.clock is None or self.clock.reduced else \
            typewriter_state(milliseconds, full)
        if state != self._state:
            self._state = state
            if self.isVisible():
                self.update()

    def set_dense(self, dense: bool) -> None:
        if self._dense != bool(dense):
            self._dense = bool(dense)
            self.updateGeometry()
            self.update()

    def _fonts(self):
        size = TYPE.stage_title - 4 if self._dense else TYPE.stage_title
        return display_font(size, tracking=.6), font(TYPE.micro - 1, bold=True, tracking=1.8)

    def sizeHint(self) -> QSize:
        brand, tagline = self._fonts()
        # Reserve the full word and the cursor, so typing never shifts the header.
        width = QFontMetricsF(brand).horizontalAdvance(WORDMARK_LEAD+WORDMARK_REST) + 12
        width = max(width, QFontMetricsF(tagline).horizontalAdvance(TEXT["brand_tagline"]) + 4)
        height = QFontMetricsF(brand).ascent() + QFontMetricsF(brand).descent()*.3 \
            + QFontMetricsF(tagline).height() + 6
        return QSize(round(width), round(height))

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        brand, tagline = self._fonts()
        metrics = QFontMetricsF(brand)
        baseline = metrics.ascent()
        shown = self.visible_text()
        lead, rest = shown[:len(WORDMARK_LEAD)], shown[len(WORDMARK_LEAD):]
        painter.setPen(Qt.PenStyle.NoPen)
        x = 0.0
        if lead:
            path = QPainterPath()
            path.addText(QPointF(0, baseline), brand, lead)
            painter.setBrush(color(COLORS.on_stage))
            painter.drawPath(path)
            x = metrics.horizontalAdvance(lead)
        if rest:
            path = QPainterPath()
            path.addText(QPointF(x, baseline), brand, rest)
            painter.setBrush(color(COLORS.brand_cyan))
            painter.drawPath(path)
            x += metrics.horizontalAdvance(rest)
        if self._state[1]:
            cap = metrics.capHeight()
            painter.setBrush(color(COLORS.cursor))
            painter.drawRect(QRectF(x + 4, baseline - cap - 2, 3, cap + 5))

        painter.setFont(tagline)
        painter.setPen(color(COLORS.on_stage_muted))
        tag_top = baseline + metrics.descent()*.3 + 4
        painter.drawText(QRectF(1, tag_top, self.width(), self.height()-tag_top),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, TEXT["brand_tagline"])
