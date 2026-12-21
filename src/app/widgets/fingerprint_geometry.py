"""Original oval ridge illustration with a lower-left loop and a gentle lean."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainter, QPainterPath, QPen, QTransform
from src.app.theme import color


def build_ridge_paths() -> tuple[QPainterPath, ...]:
    """Hand-authored curves inspired by the reference's silhouette and flow."""
    paths = []
    for index in range(17):
        fraction = index / 16
        cx, cy = 54 - 7*fraction, 51 + 8*fraction
        rx, ry = 35 - 29*fraction, 46 - 37*fraction
        path = QPainterPath(QPointF(cx - .54*rx, cy + .82*ry))
        path.cubicTo(cx - 1.16*rx, cy + .43*ry,
                     cx - 1.10*rx, cy - .43*ry, cx - .60*rx, cy - .83*ry)
        path.cubicTo(cx - .22*rx, cy - 1.12*ry,
                     cx + .45*rx, cy - 1.02*ry, cx + .80*rx, cy - .58*ry)
        path.cubicTo(cx + 1.07*rx, cy - .24*ry,
                     cx + 1.02*rx, cy + .40*ry, cx + .63*rx, cy + .78*ry)
        path.cubicTo(cx + .36*rx, cy + 1.00*ry,
                     cx + .10*rx, cy + 1.07*ry, cx - .13*rx, cy + .97*ry)
        paths.append(path)
    core = QPainterPath(QPointF(45.5, 63))
    core.cubicTo(42, 60, 44, 53, 47, 54.5)
    core.cubicTo(50, 56, 48.5, 61, 46.5, 60)
    paths.append(core)
    lean = QTransform(1.0, 0.0, -.20, 1.0, 10.0, 0.0)
    return tuple(lean.map(path) for path in paths)


def paint_static_fingerprint(painter: QPainter, rect: QRectF,
                             paths: tuple[QPainterPath, ...], ink: str,
                             stroke: float = 1.35) -> None:
    """Keep the emblem's proportions consistent in square application icons."""
    side = min(rect.width(), rect.height())
    painter.save()
    painter.translate(rect.center().x()-side/2, rect.center().y()-side/2)
    painter.scale(side/100, side/100)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(color(ink), stroke, Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    for path in paths:
        painter.drawPath(path)
    painter.restore()
