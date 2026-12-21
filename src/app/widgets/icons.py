"""Original vector geometry. No external assets or biometric sample data."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPainterPath, QPen, QPixmap

from src.app.theme import COLORS, LAYOUT, color
from src.app.widgets.fingerprint_geometry import build_ridge_paths, paint_static_fingerprint


def paint_icon(painter: QPainter, name: str, rect: QRectF, ink: str = COLORS.text_secondary) -> None:
    """Paint a lightweight icon in normalized 24-unit coordinates."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(rect.x(), rect.y())
    painter.scale(rect.width() / 24, rect.height() / 24)
    painter.setPen(QPen(color(ink), LAYOUT.icon_stroke, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                        Qt.PenJoinStyle.RoundJoin))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    path = QPainterPath()
    if name == "brand":
        paint_static_fingerprint(painter, QRectF(0, 0, 24, 24),
                                 build_ridge_paths()[::2], ink, stroke=2.3)
    elif name == "command":
        for x, y in ((3, 3), (14, 3), (3, 14), (14, 14)):
            painter.drawRoundedRect(QRectF(x, y, 7, 7), 1, 1)
    elif name == "damage":
        painter.drawRoundedRect(QRectF(3, 3, 18, 18), 2, 2)
        path.moveTo(14, 3); path.lineTo(9, 10); path.lineTo(15, 13); path.lineTo(10, 21)
    elif name == "restore":
        path.moveTo(12, 2); path.lineTo(14.5, 9.5); path.lineTo(22, 12)
        path.lineTo(14.5, 14.5); path.lineTo(12, 22); path.lineTo(9.5, 14.5)
        path.lineTo(2, 12); path.lineTo(9.5, 9.5); path.closeSubpath()
    elif name == "quality":
        path.moveTo(3, 3); path.lineTo(3, 21); path.lineTo(22, 21)
        path.moveTo(6, 16); path.lineTo(11, 11); path.lineTo(15, 13); path.lineTo(21, 5)
    elif name == "matching":
        painter.drawEllipse(QRectF(2, 5, 13, 14)); painter.drawEllipse(QRectF(10, 5, 12, 14))
        painter.drawLine(QPointF(8, 12), QPointF(16, 12))
    elif name == "reports":
        path.moveTo(5, 2); path.lineTo(15, 2); path.lineTo(20, 7); path.lineTo(20, 22)
        path.lineTo(5, 22); path.closeSubpath()
        for y in (10, 14, 18):
            path.moveTo(9, y); path.lineTo(16, y)
    elif name == "upload":
        path.moveTo(3, 8); path.lineTo(3, 20); path.lineTo(21, 20); path.lineTo(21, 8)
        path.moveTo(12, 16); path.lineTo(12, 3)
        path.moveTo(7, 8); path.lineTo(12, 3); path.lineTo(17, 8)
    elif name == "folder":
        path.moveTo(3, 6)
        path.lineTo(9, 6)
        path.lineTo(11, 8)
        path.lineTo(21, 8)
        path.lineTo(21, 20)
        path.lineTo(3, 20)
        path.closeSubpath()
        path.moveTo(3, 11)
        path.lineTo(21, 11)
    elif name == "monitor":
        painter.drawRoundedRect(QRectF(3, 4, 18, 12), 1, 1)
        painter.drawLine(QPointF(12, 16), QPointF(12, 20))
        painter.drawLine(QPointF(8, 20), QPointF(16, 20))
    elif name == "hourglass":
        path.moveTo(6, 3)
        path.lineTo(18, 3)
        path.lineTo(18, 7)
        path.lineTo(14, 12)
        path.lineTo(18, 17)
        path.lineTo(18, 21)
        path.lineTo(6, 21)
        path.lineTo(6, 17)
        path.lineTo(10, 12)
        path.lineTo(6, 7)
        path.closeSubpath()
        path.moveTo(9, 18)
        path.lineTo(15, 18)
    elif name in ("plus", "minus"):
        painter.drawLine(QPointF(5, 12), QPointF(19, 12))
        if name == "plus":
            painter.drawLine(QPointF(12, 5), QPointF(12, 19))
    elif name == "fit":
        for x, y, dx, dy in ((3, 3, 6, 6), (21, 3, -6, 6), (3, 21, 6, -6), (21, 21, -6, -6)):
            path.moveTo(x, y + dy); path.lineTo(x, y); path.lineTo(x + dx, y)
    elif name == "compare":
        painter.drawRoundedRect(QRectF(3, 4, 18, 16), 2, 2)
        painter.drawLine(QPointF(12, 2), QPointF(12, 22))
        path.moveTo(8, 9); path.lineTo(5, 12); path.lineTo(8, 15)
        path.moveTo(16, 9); path.lineTo(19, 12); path.lineTo(16, 15)
    elif name in ("expand", "collapse"):
        corners = ((3, 3, 1, 1), (21, 3, -1, 1), (3, 21, 1, -1), (21, 21, -1, -1))
        if name == "collapse":
            corners = ((9, 9, -1, -1), (15, 9, 1, -1), (9, 15, -1, 1), (15, 15, 1, 1))
        for x, y, dx, dy in corners:
            path.moveTo(x+dx*6, y)
            path.lineTo(x, y)
            path.lineTo(x, y+dy*6)
            path.moveTo(x, y)
            path.lineTo(x+dx*7, y+dy*7)
    elif name == "layers":
        path.moveTo(2, 8); path.lineTo(12, 3); path.lineTo(22, 8); path.lineTo(12, 13); path.closeSubpath()
        for y in (13, 18):
            path.moveTo(2, y); path.lineTo(12, y + 5); path.lineTo(22, y)
    elif name == "pan":
        painter.drawEllipse(QRectF(5, 5, 14, 14))
        for a, b in (((12, 2), (12, 7)), ((12, 17), (12, 22)), ((2, 12), (7, 12)), ((17, 12), (22, 12))):
            painter.drawLine(QPointF(*a), QPointF(*b))
    elif name == "chevron":
        path.moveTo(8, 6); path.lineTo(14, 12); path.lineTo(8, 18)
    elif name == "settings":
        for y in (5, 12, 19):
            painter.drawLine(QPointF(3, y), QPointF(21, y))
        for x, y in ((9, 5), (16, 12), (7, 19)):
            painter.drawEllipse(QRectF(x - 2, y - 2, 4, 4))
    elif name == "keyboard":
        painter.drawRoundedRect(QRectF(2, 5, 20, 14), 2, 2)
        for x in (6, 10, 14, 18):
            for y in (9, 12):
                painter.drawPoint(QPointF(x, y))
        painter.drawLine(QPointF(7, 16), QPointF(17, 16))
    elif name == "info":
        painter.drawEllipse(QRectF(3, 3, 18, 18))
        path.moveTo(12, 10); path.lineTo(12, 17)
        painter.drawEllipse(QRectF(11.5, 6.5, 1, 1))
    else:
        raise ValueError(f"Unknown programmatic icon: {name}")
    painter.drawPath(path)
    painter.restore()


def make_icon(name: str, ink: str = COLORS.text_secondary) -> QIcon:
    """Rasterize explicit normal, selected and disabled inks once per icon."""
    icon = QIcon()
    brand_paths = build_ridge_paths() if name == "brand" else None
    active_ink = COLORS.on_primary if ink == COLORS.on_primary else COLORS.blue
    variants = (
        (QIcon.Mode.Normal, QIcon.State.Off, ink),
        (QIcon.Mode.Normal, QIcon.State.On, active_ink),
        (QIcon.Mode.Active, QIcon.State.Off, active_ink),
        (QIcon.Mode.Active, QIcon.State.On, active_ink),
        (QIcon.Mode.Selected, QIcon.State.Off, active_ink),
        (QIcon.Mode.Selected, QIcon.State.On, active_ink),
        (QIcon.Mode.Disabled, QIcon.State.Off, COLORS.disabled),
        (QIcon.Mode.Disabled, QIcon.State.On, COLORS.disabled),
    )
    for variant_ink in dict.fromkeys(variant[2] for variant in variants):
        for size in (16, 24, 32, 48, 64):
            pixmap = QPixmap(size * 2, size * 2)
            pixmap.setDevicePixelRatio(2)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            rect = QRectF(1, 1, size - 2, size - 2)
            if brand_paths is None:
                paint_icon(painter, name, rect, variant_ink)
            else:
                paint_static_fingerprint(painter, rect,
                                         brand_paths[::2] if size <= 24 else brand_paths,
                                         variant_ink, stroke=2.3 if size <= 24 else 1.35)
            painter.end()
            for mode, state, mode_ink in variants:
                if mode_ink == variant_ink:
                    icon.addPixmap(pixmap, mode, state)
    return icon
