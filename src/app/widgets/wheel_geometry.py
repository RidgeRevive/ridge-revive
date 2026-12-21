"""One annular path shared by wheel painting and pointer hit testing."""
from math import cos, radians, sin

from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QPainterPath


def annular_sector(center: QPointF, inner: float, outer: float,
                   start: float, end: float) -> QPainterPath:
    """Angles run clockwise from the right-hand axis in widget coordinates."""
    outside = QRectF(center.x()-outer, center.y()-outer, 2*outer, 2*outer)
    inside = QRectF(center.x()-inner, center.y()-inner, 2*inner, 2*inner)
    path = QPainterPath()
    path.arcMoveTo(outside, -start)
    path.arcTo(outside, -start, start-end)
    angle = radians(end)
    path.lineTo(center + QPointF(inner*cos(angle), inner*sin(angle)))
    path.arcTo(inside, -end, end-start)
    path.closeSubpath()
    return path


def visible_wheel_sections(center: QPointF, inner: float, outer: float,
                           angle: float, half_span: float) -> tuple[tuple[QPainterPath, float], ...]:
    """Clip opposite copies of a page to the right half of the rotating ring."""
    sections = []
    for offset in (0, 180):
        heading = (angle+offset+180) % 360-180
        start = max(-90.0, heading-half_span)
        end = min(90.0, heading+half_span)
        if end > start:
            sections.append((annular_sector(center, inner, outer, start, end), heading))
    return tuple(sections)
