"""Write a restoration result to a one-page PDF with Qt's own PDF writer."""
from datetime import datetime

import numpy as np
from PySide6.QtCore import QMarginsF, QRectF, Qt
from PySide6.QtGui import QFont, QImage, QPageLayout, QPageSize, QPainter, QPdfWriter, QPen, QColor

SIDE_BY_SIDE = "side_by_side"
RESTORED_ONLY = "restored_only"


def _qimage(pixels: np.ndarray) -> QImage:
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    height, width = pixels.shape
    return QImage(pixels.data, width, height, width, QImage.Format.Format_Grayscale8).copy()


def _fit(image: QImage, area: QRectF) -> QRectF:
    scale = min(area.width()/image.width(), area.height()/image.height())
    width, height = image.width()*scale, image.height()*scale
    return QRectF(area.left()+(area.width()-width)/2, area.top(), width, height)


def export_pdf(path: str, original: np.ndarray, restored: np.ndarray, *, layout: str,
               details: list[tuple[str, str]] = (), title: str = "RidgeRevive restoration report",
               original_caption: str = "Original", restored_caption: str = "Restored") -> None:
    """Render the actual pixels; nothing is resampled or enhanced beyond print scaling."""
    if layout not in (SIDE_BY_SIDE, RESTORED_ONLY):
        raise ValueError("Unknown PDF layout")
    if original.shape != restored.shape:
        raise ValueError("Original and restored images must share coordinates")
    writer = QPdfWriter(path)
    writer.setTitle(title)
    writer.setCreator("RidgeRevive")
    writer.setResolution(300)
    landscape = layout == SIDE_BY_SIDE and original.shape[1]*2 > original.shape[0]
    writer.setPageLayout(QPageLayout(
        QPageSize(QPageSize.PageSizeId.A4),
        QPageLayout.Orientation.Landscape if landscape else QPageLayout.Orientation.Portrait,
        QMarginsF(15, 15, 15, 15), QPageLayout.Unit.Millimeter))
    painter = QPainter()
    if not painter.begin(writer):
        raise OSError("The PDF file could not be written")
    try:
        page = QRectF(painter.viewport())
        dpi = writer.resolution()
        pt = dpi/72

        def text_font(size: float, bold: bool = False) -> QFont:
            result = QFont("Segoe UI")
            result.setPixelSize(round(size*pt))
            result.setBold(bold)
            return result

        ink, muted = QColor("#172B49"), QColor("#5A6B85")
        painter.setPen(ink)
        painter.setFont(text_font(18, True))
        heading = QRectF(page.left(), page.top(), page.width(), 28*pt)
        painter.drawText(heading, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
        painter.setPen(muted)
        painter.setFont(text_font(9))
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        painter.drawText(heading, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, stamp)

        detail_rows = list(details)
        line = 14*pt
        details_height = (len(detail_rows)+1)*line if detail_rows else 0
        caption_height = 18*pt
        top = heading.bottom()+12*pt
        images_area = QRectF(page.left(), top, page.width(),
                             page.bottom()-top-details_height-caption_height-10*pt)
        panels = ([(original, original_caption), (restored, restored_caption)]
                  if layout == SIDE_BY_SIDE else [(restored, restored_caption)])
        gap = 10*pt
        width = (images_area.width()-gap*(len(panels)-1))/len(panels)
        bottom = images_area.top()
        for index, (pixels, caption) in enumerate(panels):
            image = _qimage(pixels)
            area = QRectF(images_area.left()+index*(width+gap), images_area.top(), width, images_area.height())
            target = _fit(image, area)
            painter.drawImage(target, image)
            painter.setPen(QPen(QColor("#C9D4E5"), max(1, pt*.6)))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(target)
            painter.setPen(ink)
            painter.setFont(text_font(10, True))
            painter.drawText(QRectF(area.left(), target.bottom()+4*pt, area.width(), caption_height),
                             Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, caption)
            bottom = max(bottom, target.bottom()+4*pt+caption_height)

        y = bottom+6*pt
        for name, value in detail_rows:
            painter.setFont(text_font(9))
            painter.setPen(muted)
            painter.drawText(QRectF(page.left(), y, page.width()*.25, line),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, name)
            painter.setPen(ink)
            painter.setFont(text_font(9, True))
            painter.drawText(QRectF(page.left()+page.width()*.25, y, page.width()*.75, line),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, value)
            y += line
    finally:
        painter.end()
