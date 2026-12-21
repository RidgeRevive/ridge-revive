"""Header brand: the animated menu emblem on its material disc and a painted wordmark."""
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QBrush, QFontMetricsF, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from src.app.motion import MotionClock
from src.app.text import TEXT
from src.app.theme import COLORS, DEPTH, LAYOUT, TYPE, color, font
from src.app.widgets.animated_logo import AnimatedLogo, FingerprintGeometry


def paint_emblem_disc(painter: QPainter, circle: QRectF, *, bottom: str = COLORS.panel_bottom,
                      outline: str = COLORS.surface_border) -> None:
    painter.setBrush(color(COLORS.shadow, DEPTH.contact_alpha))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(circle.translated(0, DEPTH.shadow_offset_y))
    gradient = QLinearGradient(circle.topLeft(), circle.bottomLeft())
    gradient.setColorAt(0, color(COLORS.panel_top))
    gradient.setColorAt(.48, color(COLORS.panel_middle))
    gradient.setColorAt(1, color(bottom))
    painter.setBrush(QBrush(gradient))
    painter.setPen(QPen(color(outline), LAYOUT.icon_stroke))
    painter.drawEllipse(circle)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(color(COLORS.light_rim), 1))
    painter.drawEllipse(circle.adjusted(2, 2, -2, -2))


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
        """Plain headings replace the gradient lead with a single navy run."""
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
            gradient.setColorAt(0, color(COLORS.blue))
            gradient.setColorAt(.55, color("#5B5BE6"))
            gradient.setColorAt(1, color(COLORS.violet))
            painter.setBrush(QBrush(gradient))
        else:
            painter.setBrush(color(COLORS.text))
        painter.drawPath(path)
        if self.rest:
            painter.setPen(color(COLORS.text))
            painter.setFont(ink)
            painter.drawText(QPointF(metrics.horizontalAdvance(self.lead), baseline), self.rest)


class Wordmark(QWidget):
    """'Ridge' in deep navy, 'Revive' in the brand gradient over three ridge arcs."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._dense = False
        self.setAccessibleName("RidgeRevive")
        self.setToolTip("RidgeRevive · " + TEXT["brand_tagline"])
        self.setSizePolicy(self.sizePolicy().Policy.Fixed, self.sizePolicy().Policy.Fixed)

    def set_dense(self, dense: bool) -> None:
        if self._dense != bool(dense):
            self._dense = bool(dense)
            self.updateGeometry()
            self.update()

    def _fonts(self):
        size = TYPE.wordmark - 2 if self._dense else TYPE.wordmark
        ridge = font(size, bold=True, tracking=-.6)
        ridge.setWeight(ridge.Weight.Black)
        revive = font(size, bold=True, tracking=-.3)
        revive.setWeight(revive.Weight.Bold)
        revive.setItalic(True)
        tagline = font(TYPE.micro - 1, bold=True, tracking=1.8)
        return ridge, revive, tagline

    def sizeHint(self) -> QSize:
        ridge, revive, tagline = self._fonts()
        width = (QFontMetricsF(ridge).horizontalAdvance("Ridge")
                 + QFontMetricsF(revive).horizontalAdvance("Revive") + 8)
        width = max(width, QFontMetricsF(tagline).horizontalAdvance(TEXT["brand_tagline"]) + 4)
        height = QFontMetricsF(ridge).height() + QFontMetricsF(tagline).height() + 4
        return QSize(round(width), round(height))

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        ridge, revive, tagline = self._fonts()
        ridge_metrics, revive_metrics = QFontMetricsF(ridge), QFontMetricsF(revive)
        baseline = ridge_metrics.ascent() + 1
        ridge_width = ridge_metrics.horizontalAdvance("Ridge")
        revive_width = revive_metrics.horizontalAdvance("Revive")

        path = QPainterPath()
        path.addText(QPointF(0, baseline), ridge, "Ridge")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color(COLORS.navy))
        painter.drawPath(path)

        left = ridge_width + 2
        gradient = QLinearGradient(QPointF(left, 0), QPointF(left+revive_width, 0))
        gradient.setColorAt(0, color(COLORS.blue))
        gradient.setColorAt(.55, color("#5B5BE6"))
        gradient.setColorAt(1, color(COLORS.violet))
        path = QPainterPath()
        path.addText(QPointF(left, baseline), revive, "Revive")
        painter.setBrush(QBrush(gradient))
        painter.drawPath(path)

        # Three ridge-like arcs sweep under "Revive", echoing the emblem.
        arc_gradient = QLinearGradient(QPointF(left, 0), QPointF(left+revive_width, 0))
        arc_gradient.setColorAt(0, color(COLORS.accent, 0))
        arc_gradient.setColorAt(.25, color(COLORS.accent))
        arc_gradient.setColorAt(1, color(COLORS.violet))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for index, (alpha, lift) in enumerate(((255, 0.0), (150, 3.2), (80, 6.4))):
            arc = QPainterPath()
            y = baseline + 4 - lift
            arc.moveTo(left - 6 + index*4, y + 2)
            arc.cubicTo(left + revive_width*.35, y + 5,
                        left + revive_width*.70, y - 1,
                        left + revive_width + 4 - index*3, y - 6)
            pen = QPen(QBrush(arc_gradient), 1.6 if index == 0 else 1.0,
                       Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setOpacity(alpha/255)
            painter.setPen(pen)
            painter.drawPath(arc)
        painter.setOpacity(1)

        painter.setFont(tagline)
        painter.setPen(color(COLORS.text_secondary))
        tag_top = ridge_metrics.height() + 4
        painter.drawText(QRectF(1, tag_top, self.width(), self.height()-tag_top),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, TEXT["brand_tagline"])
