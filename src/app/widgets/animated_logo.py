"""Cached oval brand geometry with a repeatable, irregular fragment animation."""
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QWidget
from src.app.motion import MotionClock, logo_completion, logo_frame, ridge_opacity
from src.app.text import TEXT
from src.app.theme import COLORS, color
from src.app.widgets.fingerprint_geometry import build_ridge_paths


class FingerprintGeometry:
    """Bounded prefix cache avoids constructing paths in animation frames."""

    def __init__(self):
        self.paths = build_ridge_paths()
        self.prefixes = tuple(
            tuple(path.trimmed(0, level / 64) for level in range(65)) for path in self.paths
        )
        fragments = []
        for index, path in enumerate(self.paths):
            count = 5 + index % 3
            weights = [1 + ((index*17 + part*29) % 11)/10 for part in range(count)]
            total, cursor = sum(weights), 0.0
            segments = []
            for part, weight in enumerate(weights):
                end = 1.0 if part == count-1 else cursor + weight/total
                segments.append(path.trimmed(cursor, end))
                cursor = end
            fragments.append(tuple(segments))
        self.fragments = tuple(fragments)

    def paint(self, painter: QPainter, rect: QRectF, *, draw: float = 1,
              fade: float = 0, tint: float = 0, opacity: float = 1,
              base: bool = True, fragment_time: float | None = None) -> None:
        frame = logo_frame(fragment_time) if fragment_time is not None else None
        completion = logo_completion(fragment_time) if frame is not None else 0.0
        if frame is not None:
            tint = frame.tint
        side = min(rect.width(), rect.height())
        painter.save()
        painter.translate(rect.center().x()-side/2, rect.center().y()-side/2)
        painter.scale(side/100, side/100)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        first, last = color(COLORS.accent), color(COLORS.violet)
        for i, prefixes in enumerate(self.prefixes):
            blend = max(0, min(1, .18 + tint * .65 + i * .018))
            ink = color(COLORS.blue)
            ink.setRgbF(first.redF() * (1-blend) + last.redF() * blend,
                        first.greenF() * (1-blend) + last.greenF() * blend,
                        first.blueF() * (1-blend) + last.blueF() * blend)
            pen = QPen(ink, 1.35, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                       Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            if frame is not None:
                if completion == 1:
                    painter.setOpacity(opacity)
                    painter.drawPath(self.paths[i])
                else:
                    for part, fragment in enumerate(self.fragments[i]):
                        visibility = ridge_opacity(fragment_time, i, part, completion)
                        if visibility > .005:
                            painter.setOpacity(opacity*visibility)
                            painter.drawPath(fragment)
                continue
            if base:
                painter.setOpacity(opacity)
                painter.drawPath(prefixes[22])
            delay = .26*i/(len(self.paths)-1)
            local_draw = max(0, min(1, (draw-delay)/(1-delay)))
            level = round((.35 + .65 * local_draw if base else local_draw) * 64)
            painter.setOpacity(opacity * (1-fade if base else 1))
            painter.drawPath(prefixes[level])
        painter.restore()


class AnimatedLogo(QWidget):
    def __init__(self, clock: MotionClock, geometry: FingerprintGeometry,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.clock, self.geometry = clock, geometry
        self.setFixedSize(54, 62)
        self.setAccessibleName(TEXT["brand_help"])
        self.setToolTip(TEXT["brand_help"])
        clock.tick.connect(self._tick)

    def _tick(self, milliseconds: float) -> None:
        if self.isVisible():
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        self.geometry.paint(painter, QRectF(self.rect()).adjusted(2, 2, -2, -2),
                            tint=.35, base=False,
                            fragment_time=None if self.clock.reduced else self.clock.milliseconds)
