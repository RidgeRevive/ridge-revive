"""A bounded, nearest-neighbour view of actual original source pixels."""
from math import floor

import numpy as np
from PySide6.QtCore import QRect, QRectF, Qt
from PySide6.QtGui import QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from src.app.text import TEXT
from src.app.theme import COLORS, LAYOUT, TYPE, color, font


class PixelDetailView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.source_image = None
        self.region = QRect()
        self.crop_image = QImage()
        self.setMinimumWidth(0)
        self.setFixedHeight(LAYOUT.detail_view_height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName(TEXT["detail_title"])
        self.setToolTip(TEXT["detail_select"])

    def set_source(self, image: np.ndarray | None) -> None:
        self.source_image = image
        self.region = QRect()
        self.crop_image = QImage()
        self.setAccessibleDescription(TEXT["detail_empty"])
        self.update()

    def set_region(self, region: QRect) -> None:
        if self.source_image is None:
            return
        height, width = self.source_image.shape
        bounded = QRect(region).intersected(QRect(0, 0, width, height))
        if bounded.isEmpty():
            return
        pixels = np.ascontiguousarray(self.source_image[bounded.y():bounded.y()+bounded.height(),
                                                       bounded.x():bounded.x()+bounded.width()])
        image = QImage(pixels.data, bounded.width(), bounded.height(), bounded.width(),
                       QImage.Format.Format_Grayscale8).copy()
        if image.isNull():
            raise ValueError("Cannot display the original pixel region")
        self.region, self.crop_image = bounded, image
        self.setAccessibleDescription(TEXT["detail_region"].format(
            x=bounded.x(), y=bounded.y(), right=bounded.right(), bottom=bounded.bottom(),
            width=bounded.width(), height=bounded.height()))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        body = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.setBrush(color(COLORS.canvas))
        painter.setPen(QPen(color(COLORS.surface_border), 1))
        painter.drawRoundedRect(body, LAYOUT.control_radius, LAYOUT.control_radius)
        if self.crop_image.isNull():
            painter.setFont(font(TYPE.caption))
            painter.setPen(color(COLORS.text_secondary))
            painter.drawText(body.adjusted(8, 8, -8, -8),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, TEXT["detail_empty"])
            return
        ratio = self.devicePixelRatioF()
        available = body.adjusted(6, 6, -6, -6)
        physical_scale = max(1, floor(min(available.width()/self.region.width(),
                                          available.height()/self.region.height())*ratio))
        scale = physical_scale/ratio
        target = QRectF(0, 0, self.region.width()*scale, self.region.height()*scale)
        target.moveCenter(available.center())
        painter.setClipRect(available)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.drawImage(target, self.crop_image)
