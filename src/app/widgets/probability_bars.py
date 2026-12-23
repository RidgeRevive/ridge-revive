"""One-line view of the classifier's top damage classes and their probabilities."""
from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QFontMetrics, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

from src.app.text import DAMAGE_LABELS, TEXT
from src.app.theme import COLORS, TYPE, color, font as theme_font

SHOWN = 3        # classes drawn; the tooltip lists all of them
BAR_WIDTH = 56   # pixels for probability 1.0
BAR_HEIGHT = 6
GAP = 6          # label - bar - value
ITEM_GAP = 18    # between classes


class ProbabilityBars(QWidget):
    """Top classes as ``label  bar  value``; the winning class is drawn in the accent color.

    Magnitude is one hue on a shared scale (the bar length), so the classes stay comparable
    and nothing depends on telling colors apart; values are always printed as text.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items: list[tuple[str, float]] = []
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setFont(theme_font(TYPE.caption))
        self.setAccessibleName(TEXT["probabilities_title"])

    @property
    def items(self) -> list[tuple[str, float]]:
        return list(self._items)

    def set_probabilities(self, probabilities) -> None:
        """``((DamageType, p), ...)`` most probable first, or None to clear."""
        self._items = [] if not probabilities else [
            (DAMAGE_LABELS[label.value], float(value)) for label, value in probabilities]
        everything = " · ".join(f"{name} {value:.0%}" for name, value in self._items)
        self.setToolTip(TEXT["probabilities_help"].format(classes=everything) if self._items else "")
        self.setAccessibleDescription(everything)
        self.setVisible(bool(self._items))
        self.updateGeometry()
        self.update()

    def _metrics(self) -> QFontMetrics:
        return QFontMetrics(self.font())

    def sizeHint(self) -> QSize:
        metrics = self._metrics()
        width = 0
        for name, value in self._items[:SHOWN]:
            width += (metrics.horizontalAdvance(name) + GAP + BAR_WIDTH + GAP
                      + metrics.horizontalAdvance(f"{value:.0%}") + ITEM_GAP)
        return QSize(max(0, width - ITEM_GAP), metrics.height() + 2)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, self.sizeHint().height())

    def paintEvent(self, _event) -> None:
        if not self._items:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        metrics = self._metrics()
        middle = self.height() / 2
        x = 0.0
        for index, (name, value) in enumerate(self._items[:SHOWN]):
            text = f"{value:.0%}"
            needed = (QFontMetrics(theme_font(TYPE.caption, bold=index == 0)).horizontalAdvance(name) + GAP + BAR_WIDTH + GAP + metrics.horizontalAdvance(text))
            if x + needed > self.width() + 0.5:
                break  # narrow console: draw only the classes that fit
            bold = index == 0
            font = theme_font(TYPE.caption, bold=bold)
            painter.setFont(font)
            painter.setPen(color(COLORS.text if bold else COLORS.text_secondary))
            name_width = QFontMetrics(font).horizontalAdvance(name)
            painter.drawText(QRectF(x, 0, name_width + 2, self.height()),
                             Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, name)
            x += name_width + GAP
            track = QRectF(x, middle - BAR_HEIGHT / 2, BAR_WIDTH, BAR_HEIGHT)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color(COLORS.border))
            painter.drawRoundedRect(track, BAR_HEIGHT / 2, BAR_HEIGHT / 2)
            if value > 0:
                fill = QRectF(track.x(), track.y(), max(BAR_HEIGHT, BAR_WIDTH * value), BAR_HEIGHT)
                painter.setBrush(color(COLORS.blue if bold else COLORS.muted))
                painter.drawRoundedRect(fill, BAR_HEIGHT / 2, BAR_HEIGHT / 2)
            x += BAR_WIDTH + GAP
            painter.setPen(color(COLORS.text if bold else COLORS.text_secondary))
            value_width = QFontMetrics(font).horizontalAdvance(text)
            painter.drawText(QRectF(x, 0, value_width + 2, self.height()),
                             Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
            x += value_width + ITEM_GAP
        painter.end()
