"""Reusable text, controls and cached ice-white material surfaces."""
from math import ceil
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QLinearGradient, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import QComboBox, QFrame, QLabel, QListView, QPushButton, QWidget
from src.app.theme import COLORS, DEPTH, LAYOUT, TYPE, color, font, stylesheet


def label(text: str, *, size: int = TYPE.body, bold: bool = False,
          role: str = "", parent: QWidget | None = None) -> QLabel:
    result = QLabel(text, parent)
    result.setTextFormat(Qt.TextFormat.PlainText)
    result.setFont(font(size, bold=bold))
    result.setProperty("role", role)
    return result


class Card(QFrame):
    """Cache the material layer separately from child controls and image pixels."""

    def __init__(self, parent: QWidget | None = None, *, radius: int = LAYOUT.radius,
                 surface: str = "panel", translucent: bool = False):
        super().__init__(parent)
        self.corner_radius = radius
        self._translucent = translucent
        self._surface_cache = QPixmap()
        self._surface_cache_key = None
        self.setObjectName("Card")
        self.setProperty("surface", surface)
        self.setContentsMargins(*self._surface_insets())
        # The cached backdrop fills the widget so decorative edge animation
        # does not require repainting opaque image children. A translucent
        # card sits on another surface and lets that surface show at its corners.
        if not translucent:
            self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def _surface_insets(self) -> tuple[int, int, int, int]:
        if self.property("surface") == "header":
            return (0, 0, 0, DEPTH.inset_bottom)
        return (DEPTH.inset_x, DEPTH.inset_top, DEPTH.inset_x, DEPTH.inset_bottom)

    def _render_surface(self) -> None:
        ratio = self.devicePixelRatioF()
        self._surface_cache = QPixmap(ceil(self.width()*ratio), ceil(self.height()*ratio))
        self._surface_cache.setDevicePixelRatio(ratio)
        self._surface_cache.fill(Qt.GlobalColor.transparent if self._translucent else color(COLORS.background))
        painter = QPainter(self._surface_cache)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        left, top, right, bottom = self._surface_insets()
        body = QRectF(self.rect()).adjusted(left+.5, top+.5, -right-.5, -bottom-.5)
        if body.isEmpty():
            painter.end()
            return

        shadow = body.translated(0, DEPTH.shadow_offset_y)
        painter.setPen(Qt.PenStyle.NoPen)
        for spread in range(DEPTH.shadow_spread, 0, -1):
            weight = (DEPTH.shadow_spread-spread+1)/DEPTH.shadow_spread
            alpha = max(1, round(DEPTH.shadow_layer_alpha*weight*weight))
            painter.setBrush(color(COLORS.shadow, alpha))
            painter.drawRoundedRect(shadow.adjusted(-spread, -spread, spread, spread),
                                    self.corner_radius+spread, self.corner_radius+spread)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color(COLORS.shadow, DEPTH.contact_alpha), 1))
        painter.drawRoundedRect(body.translated(0, 1), self.corner_radius, self.corner_radius)

        bottoms = {"header": COLORS.header_bottom, "console": COLORS.console_bottom}
        gradient = QLinearGradient(body.topLeft(), body.bottomLeft())
        gradient.setColorAt(0, color(COLORS.panel_top))
        gradient.setColorAt(.48, color(COLORS.panel_middle))
        gradient.setColorAt(1, color(bottoms.get(self.property("surface"), COLORS.panel_bottom)))
        painter.setBrush(QBrush(gradient))
        painter.setPen(QPen(color(COLORS.surface_border), LAYOUT.border_width))
        painter.drawRoundedRect(body, self.corner_radius, self.corner_radius)

        inset = DEPTH.inner_rim_inset
        rim = body.adjusted(inset, inset, -inset, -inset)
        highlight = QLinearGradient(rim.topLeft(), rim.bottomLeft())
        highlight.setColorAt(0, color(COLORS.light_rim, 245))
        highlight.setColorAt(1, color(COLORS.light_rim, 70))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QBrush(highlight), 1))
        radius = max(0, self.corner_radius-inset)
        painter.drawRoundedRect(rim, radius, radius)
        painter.end()

    def event(self, event):
        result = super().event(event)
        if not hasattr(self, "_surface_cache_key"):
            return result
        changed_surface = (event.type() == QEvent.Type.DynamicPropertyChange
                           and bytes(event.propertyName()) == b"surface")
        if changed_surface:
            self.setContentsMargins(*self._surface_insets())
        if changed_surface or event.type() in (QEvent.Type.PaletteChange, QEvent.Type.StyleChange,
                                               QEvent.Type.DevicePixelRatioChange):
            self._surface_cache_key = None
            self.update()
        return result

    def paintEvent(self, event):
        if self.width() <= 0 or self.height() <= 0:
            return
        key = (self.width(), self.height(), self.devicePixelRatioF(), self.corner_radius,
               self.property("surface"))
        if self._surface_cache_key != key:
            self._render_surface()
            self._surface_cache_key = key
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._surface_cache)


class SelectionCombo(QComboBox):
    """Keep a visible dropdown affordance with the application's Fusion theme."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        view = QListView(self)
        view.setUniformItemSizes(True)
        view.setSpacing(1)
        view.setFrameShape(QFrame.Shape.NoFrame)
        view.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        view.setStyleSheet(stylesheet())
        palette = view.palette()
        palette.setColor(QPalette.ColorRole.Base, color(COLORS.panel))
        palette.setColor(QPalette.ColorRole.Text, color(COLORS.text))
        palette.setColor(QPalette.ColorRole.Highlight, color(COLORS.secondary))
        palette.setColor(QPalette.ColorRole.HighlightedText, color(COLORS.blue))
        view.setPalette(palette)
        self.setView(view)
        self.setMaxVisibleItems(8)

    def showPopup(self):
        view = self.view()
        widest = max((view.sizeHintForColumn(column) for column in range(self.model().columnCount())),
                     default=0)
        view.setMinimumWidth(max(self.width(), widest + 28))
        super().showPopup()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink = COLORS.text_secondary if self.isEnabled() else COLORS.disabled
        painter.setPen(QPen(color(ink), LAYOUT.icon_stroke, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap))
        x, y = self.width()-15, self.height()/2
        painter.drawLine(QPointF(x-3, y-1), QPointF(x, y+2))
        painter.drawLine(QPointF(x, y+2), QPointF(x+3, y-1))


def action(text: str, *, primary: bool = False, enabled: bool = True) -> QPushButton:
    button = QPushButton(text)
    button.setProperty("primary", primary)
    button.setEnabled(enabled)
    button.setCursor(Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.ArrowCursor)
    button.setMinimumHeight(LAYOUT.control_min_height)
    button.setAccessibleName(text)
    return button
