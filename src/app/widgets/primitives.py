"""Reusable text, controls and cached pinned-note surfaces."""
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

    _created = 0

    def __init__(self, parent: QWidget | None = None, *, radius: int = LAYOUT.radius,
                 surface: str = "panel", translucent: bool = False):
        super().__init__(parent)
        self.corner_radius = radius
        # Each pinned note gets its own fixed tape tilt, in creation order.
        Card._created += 1
        self._tape_angle = (-3.0, 2.5, -1.5, 3.5, -2.2, 1.8)[Card._created % 6]
        self._tape_shift = (0.0, .06, -.05, .03, -.08, .04)[Card._created % 6]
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
        self._surface_cache.fill(Qt.GlobalColor.transparent if self._translucent else color(COLORS.stage))
        painter = QPainter(self._surface_cache)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.property("surface") == "header":
            self._paint_header_band(painter)
            painter.end()
            return
        left, top, right, bottom = self._surface_insets()
        body = QRectF(self.rect()).adjusted(left+.5, top+.5, -right-.5, -bottom-.5)
        if body.isEmpty():
            painter.end()
            return
        if self._translucent:
            self._paint_material(painter, body)
        else:
            self._paint_note(painter, body)
        painter.end()

    def _paint_header_band(self, painter: QPainter) -> None:
        """The top bar is part of the evidence board, with a thin cyan rule under it."""
        band = QRectF(self.rect()).adjusted(0, 0, 0, -DEPTH.inset_bottom)
        gradient = QLinearGradient(band.topLeft(), band.bottomLeft())
        gradient.setColorAt(0, color(COLORS.stage_deep))
        gradient.setColorAt(1, color(COLORS.stage))
        painter.fillRect(band, QBrush(gradient))
        rule = QLinearGradient(band.bottomLeft(), band.bottomRight())
        rule.setColorAt(0, color(COLORS.brand_cyan, 0))
        rule.setColorAt(.25, color(COLORS.brand_cyan, 150))
        rule.setColorAt(.75, color(COLORS.violet, 150))
        rule.setColorAt(1, color(COLORS.violet, 0))
        painter.setPen(QPen(QBrush(rule), 1))
        painter.drawLine(QPointF(band.left(), band.bottom()-.5), QPointF(band.right(), band.bottom()-.5))

    def _paint_note(self, painter: QPainter, body: QRectF) -> None:
        """A paper note pinned to the board with a strip of translucent tape."""
        radius = min(self.corner_radius, DEPTH.note_radius)
        painter.setPen(Qt.PenStyle.NoPen)
        shadow = body.translated(2, DEPTH.shadow_offset_y+2)
        for spread in range(DEPTH.shadow_spread, 0, -1):
            weight = (DEPTH.shadow_spread-spread+1)/DEPTH.shadow_spread
            painter.setBrush(color(COLORS.note_shadow, max(1, round(DEPTH.note_shadow_alpha*weight*weight))))
            painter.drawRoundedRect(shadow.adjusted(-spread, -spread, spread, spread),
                                    radius+spread, radius+spread)
        gradient = QLinearGradient(body.topLeft(), body.bottomLeft())
        gradient.setColorAt(0, color(COLORS.note_top))
        gradient.setColorAt(1, color(COLORS.note_bottom))
        painter.setBrush(QBrush(gradient))
        painter.drawRoundedRect(body, radius, radius)

        tape_width = max(64.0, min(118.0, body.width()*.2))
        tape = QRectF(-tape_width/2, -10, tape_width, 20)
        painter.save()
        painter.translate(body.center().x() + body.width()*self._tape_shift, body.top()+3)
        painter.rotate(self._tape_angle)
        painter.setBrush(color(COLORS.note_tape, 215))
        painter.drawRect(tape)
        painter.setBrush(color(COLORS.light_rim, 70))
        painter.drawRect(QRectF(tape.left(), tape.top(), tape.width(), 5))
        painter.restore()

    def _paint_material(self, painter: QPainter, body: QRectF) -> None:
        """Nested translucent surfaces keep the soft light material."""
        shadow = body.translated(0, DEPTH.shadow_offset_y)
        painter.setPen(Qt.PenStyle.NoPen)
        for spread in range(DEPTH.shadow_spread, 0, -1):
            weight = (DEPTH.shadow_spread-spread+1)/DEPTH.shadow_spread
            alpha = max(1, round(DEPTH.shadow_layer_alpha*weight*weight))
            painter.setBrush(color(COLORS.shadow, alpha))
            painter.drawRoundedRect(shadow.adjusted(-spread, -spread, spread, spread),
                                    self.corner_radius+spread, self.corner_radius+spread)
        gradient = QLinearGradient(body.topLeft(), body.bottomLeft())
        gradient.setColorAt(0, color(COLORS.panel_top))
        gradient.setColorAt(.48, color(COLORS.panel_middle))
        gradient.setColorAt(1, color(COLORS.panel_bottom))
        painter.setBrush(QBrush(gradient))
        frame = QLinearGradient(body.topLeft(), body.bottomRight())
        frame.setColorAt(0, color(COLORS.frame_blue))
        frame.setColorAt(1, color(COLORS.frame_violet))
        painter.setPen(QPen(QBrush(frame), LAYOUT.border_width))
        painter.drawRoundedRect(body, self.corner_radius, self.corner_radius)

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
        # Size the list to its rows so every choice shows without scroll arrows.
        rows = min(self.count(), self.maxVisibleItems())
        content = sum(view.sizeHintForRow(row) for row in range(rows)) + 2*view.spacing()*rows
        chrome = 2*view.frameWidth() + 2*(4 + LAYOUT.border_width) + 4
        view.setMinimumHeight(content + chrome)
        super().showPopup()
        popup = view.window()
        if popup is not view and popup.height() < content + chrome:
            popup.resize(popup.width(), content + chrome)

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
