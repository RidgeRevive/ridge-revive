"""Bounded preview loading through the audited integration I/O API."""
from math import isfinite
from numbers import Real
from pathlib import Path
from collections.abc import Callable
import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRect, QRectF, QRunnable, QThreadPool, Qt, Signal, Slot
from PySide6.QtGui import QImage, QImageReader, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QMenu, QProgressBar, QToolButton, QVBoxLayout, QWidget
from src.integration import load_grayscale
from src.common.contracts import RestorationRequest, RestorationResult
from src.app.motion import MotionClock
from src.app.text import TEXT
from src.app.theme import COLORS, LAYOUT, SPACE, TYPE, color, font
from src.app.widgets.icons import make_icon
from src.app.widgets.animated_logo import FingerprintGeometry
from src.app.widgets.fingerprint_geometry import build_ridge_paths, paint_static_fingerprint
from src.app.widgets.primitives import Card, action, label

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 16_000_000
MAX_SIDE = 8192
DETAIL_HANDLE = 7.0  # Display pixels within which an edge or corner handle is grabbed.
DETAIL_MIN_SIZE = 4  # Smallest close-up region, in source pixels.
CLICK_SLOP = 3.0     # A press that moves less than this is a click.
_HANDLE_CURSORS = {"tl": Qt.CursorShape.SizeFDiagCursor, "br": Qt.CursorShape.SizeFDiagCursor,
                   "tr": Qt.CursorShape.SizeBDiagCursor, "bl": Qt.CursorShape.SizeBDiagCursor,
                   "l": Qt.CursorShape.SizeHorCursor, "r": Qt.CursorShape.SizeHorCursor,
                   "t": Qt.CursorShape.SizeVerCursor, "b": Qt.CursorShape.SizeVerCursor,
                   "move": Qt.CursorShape.SizeAllCursor}


class PreviewSignals(QObject):
    completed = Signal(object, str)


class PreviewTask(QRunnable):
    """One bounded file decode; no Qt widgets, algorithms, or mutable global state."""
    def __init__(self, path: str | Path):
        super().__init__()
        self.path = path
        self.signals = PreviewSignals()

    def run(self) -> None:
        try:
            image = read_preview(self.path)
        except Exception:
            # Do not log paths or decoder payloads. Report the failed action in UI.
            self.signals.completed.emit(None, TEXT["load_failed"] + " " + TEXT["load_limit"])
        else:
            self.signals.completed.emit(image, "")


def read_preview(path: str | Path) -> np.ndarray:
    """Header preflight before decoding; return an immutable original-size snapshot."""
    source = Path(path)
    if not source.is_file() or not 0 < source.stat().st_size <= MAX_FILE_BYTES:
        raise ValueError(TEXT["load_limit"])
    reader = QImageReader(str(source))
    reader.setAutoTransform(False)
    size = reader.size()
    if (not size.isValid() or size.width() > MAX_SIDE or size.height() > MAX_SIDE
            or size.width() * size.height() > MAX_PIXELS):
        raise ValueError(TEXT["load_limit"])
    image = load_grayscale(source)
    if (image.shape != (size.height(), size.width()) or image.size > MAX_PIXELS
            or image.dtype != np.uint8 or image.ndim != 2):
        raise ValueError(TEXT["load_failed"])
    return np.frombuffer(image.tobytes(), np.uint8).reshape(image.shape)


class FingerprintPlaceholder(QWidget):
    """An original synthetic emblem, separate from the loaded image surface."""

    def __init__(self, clock: MotionClock | None = None,
                 geometry: FingerprintGeometry | None = None):
        super().__init__()
        self.clock, self.geometry = clock, geometry
        self.paths = build_ridge_paths() if geometry is None else geometry.paths
        self.setFixedSize(230, 260)
        self.setToolTip(TEXT["brand_help"])
        if clock is not None:
            clock.tick.connect(self._tick)

    def _tick(self, milliseconds: float) -> None:
        if self.isVisible():
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(color(COLORS.secondary, 140))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QRectF(8, 25, 214, 214))
        emblem = QRectF(14, 12, 202, 240)
        if self.clock is not None and self.geometry is not None:
            self.geometry.paint(painter, emblem, base=False, tint=.35,
                                fragment_time=None if self.clock.reduced else self.clock.milliseconds)
        else:
            paint_static_fingerprint(painter, emblem, self.paths, COLORS.blue)
        painter.setPen(QPen(color(COLORS.blue, 160), 1.5))
        for x, y, dx, dy in ((3, 10, 19, 19), (227, 10, -19, 19),
                             (3, 250, 19, -19), (227, 250, -19, -19)):
            painter.drawLine(QPointF(x, y), QPointF(x+dx, y))
            painter.drawLine(QPointF(x, y), QPointF(x, y+dy))


class BiometricViewport(QWidget):
    """Display-only zoom and pan, with one inverse source-coordinate transform."""

    view_changed = Signal()
    pixel_hovered = Signal(object)
    detail_selected = Signal(object)
    MIN_ZOOM = 0.01
    MAX_ZOOM = 16.0
    ZOOM_STEP = 1.25

    def __init__(self, clock: MotionClock | None = None,
                 geometry: FingerprintGeometry | None = None):
        super().__init__()
        self.original_image: np.ndarray | None = None
        self.exclusion_mask: np.ndarray | None = None
        self.display_image = QImage()
        self._restoration_result: RestorationResult | None = None
        self._result_image = QImage()
        self._comparison_active = False
        self._fit_mode = True
        self._zoom = 1.0
        self._center = QPointF()
        self._drag_position: QPointF | None = None
        self._hover_position: QPointF | None = None
        self._hover_sample: tuple[int, int, int] | None = None
        self._detail_region = QRect()
        # (mode, press position, source anchor, region at press) while the
        # close-up region is drawn, moved or resized with the left button.
        self._region_drag: tuple[str, QPointF, QPointF, QRect] | None = None
        self.drop_active = False
        self.setMinimumSize(LAYOUT.viewport_min_width, LAYOUT.viewport_min_height)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName(TEXT["image_title"])
        self.setAccessibleDescription(TEXT["image_keyboard_help"])
        self.setToolTip(TEXT["view_help"]+"\n"+TEXT["detail_select"])
        self.empty_state = QWidget(self)
        self.empty_layout = QHBoxLayout(self.empty_state)
        self.empty_layout.setContentsMargins(36, 26, 36, 26)
        self.empty_layout.setSpacing(28)
        self.empty_copy = QWidget()
        column = QVBoxLayout(self.empty_copy)
        self.empty_column = column
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(14)
        column.addStretch()
        self.empty_title = label(TEXT["empty_title"], size=36, bold=True)
        self.empty_title.setWordWrap(True)
        column.addWidget(self.empty_title)
        self.description = label(TEXT["empty_description"], size=15, role="secondary")
        self.description.setWordWrap(True)
        column.addWidget(self.description)
        self.empty_actions = QHBoxLayout()
        self.empty_actions.addStretch()
        column.addLayout(self.empty_actions)
        self.drop_hint = label(TEXT["drop_hint"], size=12, role="secondary")
        column.addWidget(self.drop_hint)
        self.file_formats = label(TEXT["file_formats"], size=11, role="secondary")
        self.file_formats.setWordWrap(True)
        column.addWidget(self.file_formats)
        column.addStretch()
        self.empty_layout.addWidget(self.empty_copy, 1)
        self.illustration = FingerprintPlaceholder(clock, geometry)
        self.empty_layout.addWidget(self.illustration, alignment=Qt.AlignmentFlag.AlignVCenter)

    @property
    def image_loaded(self) -> bool:
        return self.original_image is not None

    def set_image(self, image: np.ndarray) -> None:
        snapshot = np.frombuffer(image.tobytes(), np.uint8).reshape(image.shape)
        height, width = snapshot.shape
        display = QImage(snapshot.data, width, height, width, QImage.Format.Format_Grayscale8).copy()
        if display.isNull():
            raise ValueError(TEXT["load_failed"])
        # Unknown verification never means all pixels verified. No request is run.
        excluded = np.frombuffer(np.ones(snapshot.shape, np.bool_).tobytes(), np.bool_).reshape(snapshot.shape)
        self.source_path = None
        self.original_image = snapshot
        self.exclusion_mask = excluded
        self.display_image = display
        self._restoration_result = None
        self._result_image = QImage()
        self._comparison_active = False
        self._detail_region = self._region_around(width//2, height//2)
        self._clear_hover()
        self.empty_state.hide()
        self.fit_to_window()
        self.detail_selected.emit(self.detail_region)

    @property
    def detail_region(self) -> QRect:
        return QRect(self._detail_region)

    def _region_around(self, x: int, y: int) -> QRect:
        height, width = self.original_image.shape
        # A click keeps the size the user chose; a new image starts at the default.
        size = self._detail_region.size() if not self._detail_region.isEmpty() else None
        rw = min(width, size.width() if size else LAYOUT.detail_region_size)
        rh = min(height, size.height() if size else LAYOUT.detail_region_size)
        return QRect(max(0, min(width-rw, x-rw//2)), max(0, min(height-rh, y-rh//2)), rw, rh)

    def select_detail_at(self, point: QPointF) -> bool:
        source = self.source_point(point)
        if source is None:
            return False
        region = self._region_around(int(source.x()), int(source.y()))
        if region != self._detail_region:
            self._detail_region = region
            self.detail_selected.emit(self.detail_region)
            self.update()
        return True

    def set_detail_region(self, region: QRect) -> bool:
        """Select a close-up region in source pixels, kept inside the image."""
        if not self.image_loaded:
            return False
        height, width = self.original_image.shape
        rw = max(min(width, DETAIL_MIN_SIZE), min(width, region.width()))
        rh = max(min(height, DETAIL_MIN_SIZE), min(height, region.height()))
        bounded = QRect(max(0, min(width-rw, region.x())), max(0, min(height-rh, region.y())), rw, rh)
        if bounded != self._detail_region:
            self._detail_region = bounded
            self.detail_selected.emit(self.detail_region)
            self.update()
        return True

    def _source_unclamped(self, point: QPointF) -> QPointF:
        target = self.image_rect()
        return QPointF((point.x()-target.x()) * self.display_image.width()/target.width(),
                       (point.y()-target.y()) * self.display_image.height()/target.height())

    def detail_handle_at(self, point: QPointF) -> str | None:
        """Which part of the close-up frame is under ``point``: a corner, an edge or the inside."""
        rect = self.detail_display_rect()
        if rect.isEmpty():
            return None
        tol = DETAIL_HANDLE
        if not rect.adjusted(-tol, -tol, tol, tol).contains(point):
            return None
        near_l, near_r = abs(point.x()-rect.left()) <= tol, abs(point.x()-rect.right()) <= tol
        near_t, near_b = abs(point.y()-rect.top()) <= tol, abs(point.y()-rect.bottom()) <= tol
        vertical = ("t" if near_t else "") + ("b" if near_b and not near_t else "")
        horizontal = ("l" if near_l else "") + ("r" if near_r and not near_l else "")
        if vertical or horizontal:
            return vertical + horizontal
        return "move"

    def _drag_region(self, point: QPointF) -> None:
        mode, _, anchor, start = self._region_drag
        source = self._source_unclamped(point)
        left, top = float(start.x()), float(start.y())
        right, bottom = left + start.width(), top + start.height()
        if mode == "new":
            left, right = sorted((anchor.x(), source.x()))
            top, bottom = sorted((anchor.y(), source.y()))
        elif mode == "move":
            dx, dy = round(source.x()-anchor.x()), round(source.y()-anchor.y())
            self.set_detail_region(start.translated(dx, dy))
            return
        else:
            left = source.x() if "l" in mode else left
            right = source.x() if "r" in mode else right
            top = source.y() if "t" in mode else top
            bottom = source.y() if "b" in mode else bottom
            left, right = sorted((left, right))
            top, bottom = sorted((top, bottom))
        height, width = self.original_image.shape
        left, top = max(0, int(np.floor(left))), max(0, int(np.floor(top)))
        right, bottom = min(width, int(np.ceil(right))), min(height, int(np.ceil(bottom)))
        self.set_detail_region(QRect(left, top, right-left, bottom-top))

    def detail_display_rect(self) -> QRectF:
        if not self.image_loaded or self._detail_region.isEmpty():
            return QRectF()
        target = self.image_rect()
        scale = target.width()/self.display_image.width()
        region = self._detail_region
        return QRectF(target.left()+region.x()*scale, target.top()+region.y()*scale,
                      region.width()*scale, region.height()*scale)

    @property
    def restoration_result(self) -> RestorationResult | None:
        return self._restoration_result

    @property
    def comparison_active(self) -> bool:
        return self._comparison_active

    def set_restoration_result(self, result: RestorationResult | None, *,
                               request: RestorationRequest | None = None) -> None:
        """Bind an actual result for the current source, retaining request identity.

        IntegrationResult.restoration can be passed directly by a future worker.
        This display binding never creates a request, runs a restorer or changes masks.
        """
        image = QImage()
        if result is not None:
            if not isinstance(result, RestorationResult) or not isinstance(request, RestorationRequest):
                raise TypeError("Expected a restoration result and its original request")
            if result.request is not request:
                raise ValueError("Result must retain the original request identity")
            if not self.image_loaded or not np.array_equal(request.image, self.original_image):
                raise ValueError("Result does not belong to the displayed source")
            # Recheck shared exclusions before accepting output for display.
            checked = RestorationResult(request, result.restored, result.exclusion_mask)
            if (result.restored.flags.writeable or result.exclusion_mask.flags.writeable
                    or not np.array_equal(checked.restored, result.restored)
                    or not np.array_equal(checked.exclusion_mask, result.exclusion_mask)):
                raise ValueError("Result must preserve the shared immutable exclusion contract")
            height, width = result.restored.shape
            image = QImage(result.restored.data, width, height, width,
                           QImage.Format.Format_Grayscale8).copy()
            if image.isNull():
                raise ValueError("Cannot display restoration result")
        self._restoration_result, self._result_image = result, image
        if result is None:
            self._comparison_active = False
        self._notify_view_change()

    def set_comparison(self, active: bool) -> None:
        self._comparison_active = bool(active) and self._restoration_result is not None
        self._notify_view_change()

    @property
    def is_fit_mode(self) -> bool:
        return self._fit_mode

    @property
    def zoom_factor(self) -> float:
        """Physical screen pixels per source pixel, including Windows scaling."""
        return self._display_scale() * self.devicePixelRatioF() if self.image_loaded else 1.0

    @property
    def can_pan(self) -> bool:
        target, available = self.image_rect(), self.view_rect()
        return (self.image_loaded and (target.width() > available.width() + .001
                                     or target.height() > available.height() + .001))

    def view_rect(self) -> QRectF:
        return QRectF(self.rect())

    def _display_scale(self) -> float:
        ratio = self.devicePixelRatioF()
        if not self._fit_mode:
            return self._zoom / ratio
        available = self.view_rect()
        return min(available.width()/self.display_image.width(),
                   available.height()/self.display_image.height(), self.MAX_ZOOM/ratio)

    def image_rect(self) -> QRectF:
        if self.display_image.isNull():
            return QRectF()
        available, scale = self.view_rect(), self._display_scale()
        width, height = self.display_image.width()*scale, self.display_image.height()*scale
        center = (QPointF(self.display_image.width()/2, self.display_image.height()/2)
                  if self._fit_mode else self._center)
        return QRectF(available.center().x()-center.x()*scale,
                      available.center().y()-center.y()*scale, width, height)

    def source_point(self, point: QPointF) -> QPointF | None:
        target = self.image_rect()
        available = self.view_rect()
        if (target.isEmpty() or not available.contains(point) or not target.contains(point)
                or point.x() >= available.right() or point.y() >= available.bottom()
                or point.x() >= target.right() or point.y() >= target.bottom()):
            return None
        return QPointF((point.x()-target.x()) * self.display_image.width()/target.width(),
                       (point.y()-target.y()) * self.display_image.height()/target.height())

    def _clamp_center(self) -> None:
        scale, available = self._display_scale(), self.view_rect()
        coordinates = []
        for center, pixels, extent in ((self._center.x(), self.display_image.width(), available.width()),
                                       (self._center.y(), self.display_image.height(), available.height())):
            half_view = extent/(2*scale)
            coordinates.append(pixels/2 if pixels <= 2*half_view else
                               max(half_view, min(pixels-half_view, center)))
        self._center = QPointF(*coordinates)

    def _refresh_cursor(self) -> None:
        hover = self._hover_position
        handle = self._region_drag[0] if self._region_drag is not None else (
            self.detail_handle_at(hover) if hover is not None and self.image_loaded else None)
        if self._drag_position is not None:
            cursor = Qt.CursorShape.ClosedHandCursor
        elif handle in _HANDLE_CURSORS:
            cursor = _HANDLE_CURSORS[handle]
        elif handle == "new" or (hover is not None and self.image_loaded
                                 and self.source_point(hover) is not None):
            cursor = Qt.CursorShape.CrossCursor
        else:
            cursor = Qt.CursorShape.ArrowCursor
        self.setCursor(cursor)

    def _notify_view_change(self) -> None:
        if self.image_loaded:
            height, width = self.original_image.shape
            description = TEXT["comparison_canvas"] if self._comparison_active else TEXT["original"]
            self.setAccessibleDescription(f"{description} · {width} × {height}. "
                                          + TEXT["image_keyboard_help"])
        self._refresh_cursor()
        self.update()
        self.view_changed.emit()
        self._update_hover_sample()

    def _update_hover_sample(self) -> None:
        sample = None
        if self._hover_position is not None and self.image_loaded:
            source = self.source_point(self._hover_position)
            if source is not None:
                x, y = int(source.x()), int(source.y())
                height, width = self.original_image.shape
                if 0 <= x < width and 0 <= y < height:
                    sample = (x, y, int(self.original_image[y, x]))
        if sample != self._hover_sample:
            self._hover_sample = sample
            self.pixel_hovered.emit(sample)

    def _clear_hover(self) -> None:
        self._hover_position = None
        self._update_hover_sample()

    def fit_to_window(self) -> None:
        if not self.image_loaded:
            return
        self._fit_mode = True
        self._center = QPointF(self.display_image.width()/2, self.display_image.height()/2)
        self._drag_position = None
        self._notify_view_change()

    def set_zoom(self, factor: float, anchor: QPointF | None = None) -> None:
        """Anchor zoom to a visible point, subject to image-edge pan limits."""
        if isinstance(factor, bool) or not isinstance(factor, Real):
            raise TypeError("Zoom must be a real number")
        if not isfinite(factor) or factor <= 0:
            raise ValueError("Zoom must be positive and finite")
        if not self.image_loaded:
            return
        available, previous = self.view_rect(), self.image_rect()
        if anchor is None or not available.contains(anchor):
            anchor = available.center()
        scale = self._display_scale()
        source = QPointF((anchor.x()-previous.x())/scale, (anchor.y()-previous.y())/scale)
        self._zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, float(factor)))
        self._fit_mode = False
        scale = self._display_scale()
        self._center = source - (anchor-available.center())/scale
        self._clamp_center()
        self._drag_position = None
        self._notify_view_change()

    def zoom_in(self) -> None:
        self.set_zoom(self.zoom_factor*self.ZOOM_STEP)

    def zoom_out(self) -> None:
        self.set_zoom(self.zoom_factor/self.ZOOM_STEP)

    def actual_size(self) -> None:
        self.set_zoom(1.0)

    def pan_by(self, delta: QPointF) -> None:
        if not self.can_pan:
            return
        self._center -= delta/self._display_scale()
        self._clamp_center()
        self._notify_view_change()

    def wheelEvent(self, event):
        self._hover_position = QPointF(event.position())
        self._update_hover_sample()
        if self.source_point(event.position()) is None:
            event.ignore()
            return
        steps = event.angleDelta().y()/120 or event.pixelDelta().y()/80
        if not steps:
            event.ignore()
            return
        factor = self.ZOOM_STEP ** max(-4.0, min(4.0, steps))
        self.set_zoom(self.zoom_factor*factor, event.position())
        event.accept()

    def mousePressEvent(self, event):
        self._hover_position = QPointF(event.position())
        self._update_hover_sample()
        position = QPointF(event.position())
        if event.button() == Qt.MouseButton.LeftButton and self.image_loaded:
            # Left button: draw a new close-up region, or move / resize the current one.
            handle = self.detail_handle_at(position)
            if handle is not None or self.source_point(position) is not None:
                self._region_drag = (handle or "new", position, self._source_unclamped(position),
                                     QRect(self._detail_region))
                self.setFocus(Qt.FocusReason.MouseFocusReason)
                event.accept()
                return
        # Right or middle button pans a magnified image.
        if (event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) and self.can_pan
                and self.source_point(event.position()) is not None):
            self._drag_position = QPointF(event.position())
            self.setFocus(Qt.FocusReason.MouseFocusReason)
            self._refresh_cursor()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        self._hover_position = QPointF(event.position())
        if self._region_drag is not None:
            if event.buttons() & Qt.MouseButton.LeftButton:
                moved = event.position()-self._region_drag[1]
                if self._region_drag[0] != "new" or abs(moved.x())+abs(moved.y()) >= CLICK_SLOP:
                    self._drag_region(QPointF(event.position()))
                self._update_hover_sample()
                event.accept()
                return
            self._region_drag = None
        if self._drag_position is not None:
            if event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
                delta = event.position()-self._drag_position
                self._drag_position = QPointF(event.position())
                self.pan_by(delta)
                self._update_hover_sample()
                event.accept()
                return
            self._drag_position = None
            self._refresh_cursor()
        self._update_hover_sample()
        self._refresh_cursor()  # Resize, move or draw cursor for what is under the pointer.
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._hover_position = QPointF(event.position())
        self._update_hover_sample()
        if event.button() == Qt.MouseButton.LeftButton and self._region_drag is not None:
            mode, pressed = self._region_drag[0], self._region_drag[1]
            moved = event.position()-pressed
            self._region_drag = None
            if mode in ("new", "move") and abs(moved.x())+abs(moved.y()) < CLICK_SLOP:
                self.select_detail_at(event.position())  # A click centers the region, same size.
            self._refresh_cursor()
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton and self._drag_position is not None:
            self._drag_position = None
            self._refresh_cursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if self.image_loaded:
            actions = {Qt.Key.Key_Plus: self.zoom_in, Qt.Key.Key_Equal: self.zoom_in,
                       Qt.Key.Key_Minus: self.zoom_out, Qt.Key.Key_0: self.fit_to_window,
                       Qt.Key.Key_1: self.actual_size,
                       Qt.Key.Key_D: lambda: self.select_detail_at(self.view_rect().center())}
            if event.key() in actions:
                actions[event.key()]()
                event.accept()
                return
            movements = {Qt.Key.Key_Left: QPointF(40, 0), Qt.Key.Key_Right: QPointF(-40, 0),
                         Qt.Key.Key_Up: QPointF(0, 40), Qt.Key.Key_Down: QPointF(0, -40)}
            if self.can_pan and event.key() in movements:
                self.pan_by(movements[event.key()])
                event.accept()
                return
        super().keyPressEvent(event)

    def focusInEvent(self, event):
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event):
        self._drag_position = None
        self._refresh_cursor()
        super().focusOutEvent(event)
        self.update()

    def leaveEvent(self, event):
        self._clear_hover()
        super().leaveEvent(event)

    def hideEvent(self, event):
        self._drag_position = None
        self._clear_hover()
        self._refresh_cursor()
        super().hideEvent(event)

    def event(self, event):
        result = super().event(event)
        if event.type() == QEvent.Type.WindowDeactivate and hasattr(self, "_hover_position"):
            self._clear_hover()
        if (event.type() in (QEvent.Type.WindowDeactivate, QEvent.Type.UngrabMouse)
                and hasattr(self, "_drag_position") and self._drag_position is not None):
            self._drag_position = None
            self._refresh_cursor()
        if event.type() == QEvent.Type.DevicePixelRatioChange and hasattr(self, "display_image"):
            if self.image_loaded and not self._fit_mode:
                self._clamp_center()
            self._notify_view_change()
        return result

    def refresh_empty_layout(self) -> None:
        self.empty_state.setGeometry(self.rect())
        expanded_height = 360 if self.empty_actions.count() > 1 else 320
        self.description.setVisible(self.height() >= 190)
        self.illustration.setVisible(self.width() >= 720 and self.height() >= expanded_height)
        self.file_formats.setVisible(self.height() >= expanded_height)
        self.drop_hint.setVisible(self.height() >= 230)
        self.empty_title.setFont(font(34 if self.width() >= 720 and self.height() >= 320 else 26, bold=True))
        gutter = 36 if self.width() >= 600 else 24
        vertical = 20 if self.height() >= 320 else 12
        self.empty_layout.setContentsMargins(gutter, vertical, gutter, vertical)
        self.empty_column.setSpacing(12 if self.height() >= 320 else 10)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh_empty_layout()
        if self.image_loaded and not self._fit_mode:
            self._clamp_center()
        self._notify_view_change()

    def paintEvent(self, event):
        painter = QPainter(self)
        # The reserved margin exposes the organic frame. Only the rectangular
        # view area carries pixels; its transform and full-image fit are unchanged.
        canvas = QPainterPath()
        canvas.addRoundedRect(self.view_rect().adjusted(.5, .5, -.5, -.5),
                              LAYOUT.canvas_radius, LAYOUT.canvas_radius)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillPath(canvas, color(COLORS.canvas))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        if self.image_loaded:
            painter.setClipPath(canvas)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.zoom_factor < 1)
            target = self.image_rect()
            visible = target.intersected(self.view_rect())
            scale = self._display_scale()
            source = QRectF((visible.x()-target.x())/scale, (visible.y()-target.y())/scale,
                            visible.width()/scale, visible.height()/scale)
            painter.drawImage(visible, self.display_image, source)
            if self._comparison_active:
                # Both halves use precisely the same target/source transform.
                right = self.view_rect()
                split = right.center().x()
                right.setLeft(split)
                painter.save()
                painter.setClipRect(right, Qt.ClipOperation.IntersectClip)
                painter.drawImage(visible, self._result_image, source)
                painter.restore()
                painter.setPen(QPen(color(COLORS.light_rim), 3))
                painter.drawLine(QPointF(split, visible.top()), QPointF(split, visible.bottom()))
                painter.setPen(QPen(color(COLORS.blue), 1))
                painter.drawLine(QPointF(split, visible.top()), QPointF(split, visible.bottom()))
            # Source-coordinate selection follows zoom/pan; it never changes pixels.
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(color(COLORS.blue, 12))
            painter.setPen(QPen(color(COLORS.light_rim), 4))
            painter.drawRect(self.detail_display_rect())
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(color(COLORS.blue), 1.5, Qt.PenStyle.DashLine))
            frame = self.detail_display_rect()
            painter.drawRect(frame)
            # Grab handles on the corners and edge midpoints for resizing.
            painter.setPen(QPen(color(COLORS.blue), 1.2))
            painter.setBrush(color(COLORS.light_rim))
            half = 3.5
            for x in (frame.left(), frame.center().x(), frame.right()):
                for y in (frame.top(), frame.center().y(), frame.bottom()):
                    if (x, y) != (frame.center().x(), frame.center().y()):
                        painter.drawRect(QRectF(x-half, y-half, 2*half, 2*half))
        painter.setClipping(False)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color(COLORS.surface_border), 1))
        painter.drawPath(canvas)
        self._paint_corners(painter)
        if self.drop_active:
            painter.setClipping(False)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(color(COLORS.blue), 2, Qt.PenStyle.DashLine))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(14, 14, -14, -14), 8, 8)

    def _paint_corners(self, painter: QPainter) -> None:
        """Four bracket marks frame the view area, as in the analysis reference."""
        area = self.view_rect().adjusted(10, 10, -10, -10)
        if area.width() < 60 or area.height() < 60:
            return
        arm = min(26.0, area.width()/5, area.height()/5)
        painter.setClipping(False)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color(COLORS.blue, 165), 2, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap))
        for x, y, dx, dy in ((area.left(), area.top(), 1, 1),
                             (area.right(), area.top(), -1, 1),
                             (area.left(), area.bottom(), 1, -1),
                             (area.right(), area.bottom(), -1, -1)):
            path = QPainterPath()
            path.moveTo(x+dx*arm, y)
            path.lineTo(x, y)
            path.lineTo(x, y+dy*arm)
            painter.drawPath(path)
        if self.hasFocus():
            painter.setClipping(False)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(color(COLORS.focus), LAYOUT.focus_width))
            painter.drawRoundedRect(self.view_rect().adjusted(-5, -5, 5, 5),
                                    LAYOUT.control_radius, LAYOUT.control_radius)


class ViewportPanel(Card):
    activity = Signal(str)
    load_finished = Signal(bool)
    loading_changed = Signal(bool)
    export_requested = Signal(str)
    focus_requested = Signal(bool)

    def __init__(self, clock: MotionClock | None = None,
                 geometry: FingerprintGeometry | None = None):
        super().__init__()
        self.setAcceptDrops(True)
        self._task: PreviewTask | None = None
        self._open_action_host: QHBoxLayout | None = None
        self._open_action_handler: Callable[[], None] = self.choose_image
        column = QVBoxLayout(self)
        column.setContentsMargins(SPACE.md, SPACE.md, SPACE.md, SPACE.sm)
        column.setSpacing(SPACE.sm)
        self.header = QHBoxLayout()
        self.header.addWidget(label(TEXT["image_title"], size=TYPE.subheading, bold=True))
        self.header.addStretch(1)
        self._header_tools_index = self.header.count()
        self.header.addStretch(1)
        self.focus_button = self._view_button("focus_expand", "expand")
        self.focus_button.setCheckable(True)
        self.focus_button.toggled.connect(self.focus_requested)
        self.header.addWidget(self.focus_button)
        self.load_button = action(TEXT["load"], primary=True)
        self.load_button.setIcon(make_icon("upload", COLORS.on_primary))
        self._loading_icon = make_icon("hourglass", COLORS.text_secondary)
        self._idle_load_icon = self.load_button.icon()
        self.load_button.setToolTip(TEXT["open_shortcut"] + "\n" + TEXT["load_limit"])
        self.load_button.clicked.connect(self._open_action_handler)
        column.addLayout(self.header)
        self.viewport = BiometricViewport(clock, geometry)
        self.viewport.empty_actions.insertWidget(0, self.load_button)
        self.toolbar_widget = Card(radius=LAYOUT.viewer_toolbar_radius, translucent=True)
        self.toolbar_widget.setAccessibleName(TEXT["viewer_tools"])
        toolbar = QHBoxLayout(self.toolbar_widget)
        toolbar.setContentsMargins(SPACE.sm, SPACE.xs, SPACE.sm, SPACE.xs)
        toolbar.setSpacing(5)
        self.zoom_out_button = self._view_button("zoom_out", "minus")
        self.zoom_in_button = self._view_button("zoom_in", "plus")
        self.actual_size_button = self._view_button("actual_size")
        self.actual_size_button.setText("1:1")
        self.actual_size_button.setCheckable(True)
        self.fit_button = self._view_button("fit", "fit")
        self.fit_button.setText(TEXT["fit_short"])
        self.fit_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.fit_button.setCheckable(True)
        self.zoom_label = label("—", size=12, role="secondary")
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_label.setFixedWidth(58)
        self.zoom_label.setAccessibleName(TEXT["zoom_level"])
        self.zoom_label.setToolTip(TEXT["actual_size"])
        for widget in (self.zoom_out_button, self.zoom_label, self.zoom_in_button,
                       self.actual_size_button, self.fit_button):
            toolbar.addWidget(widget)
        self.compare_button = self._view_button("compare_help", "compare")
        self.compare_button.setText(TEXT["compare"])
        self.compare_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.compare_button.setCheckable(True)
        self.compare_button.toggled.connect(self.viewport.set_comparison)
        toolbar.addWidget(self.compare_button)
        # One button exports the actual result; its menu picks the page layout.
        self.export_button = self._view_button("export_pdf", "reports")
        self.export_button.setText(TEXT["export_short"])
        self.export_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.export_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        export_menu = QMenu(self.export_button)
        export_menu.addAction(TEXT["export_side_by_side"]).triggered.connect(
            lambda: self.export_requested.emit("side_by_side"))
        export_menu.addAction(TEXT["export_restored"]).triggered.connect(
            lambda: self.export_requested.emit("restored_only"))
        self.export_button.setMenu(export_menu)
        toolbar.addWidget(self.export_button)
        self.zoom_out_button.clicked.connect(lambda: self.viewport.zoom_out())
        self.zoom_in_button.clicked.connect(lambda: self.viewport.zoom_in())
        self.actual_size_button.clicked.connect(lambda: self.viewport.actual_size())
        self.fit_button.clicked.connect(lambda: self.viewport.fit_to_window())
        self.viewport.view_changed.connect(self._update_view_controls)
        # View tools share the title row so the image keeps the vertical space.
        self.header.insertWidget(self._header_tools_index, self.toolbar_widget)
        # The canvas fills the whole card: no decorative frame or padding
        # takes space away from the image.
        column.addWidget(self.viewport, 1)
        self.comparison_status = label(TEXT["result_pending"], size=TYPE.caption, role="secondary")
        self.comparison_status.setWordWrap(True)
        self.comparison_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(3)
        self.progress.setAccessibleName(TEXT["loading"])
        policy = self.progress.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.progress.setSizePolicy(policy)
        column.addWidget(self.progress)
        self.progress.hide()
        self.metadata = label(TEXT["empty_meta"], size=12, role="secondary")
        self.metadata.setMinimumWidth(0)
        self.metadata.setWordWrap(True)
        self.pixel_readout = label(TEXT["pixel_empty"], size=12, role="secondary")
        self.pixel_readout.setFont(font(12, mono=True))
        self.pixel_readout.setAccessibleName(TEXT["pixel_label"])
        self.pixel_readout.setToolTip(TEXT["pixel_help"])
        self.pixel_readout.setMinimumWidth(0)
        self.pixel_readout.setWordWrap(True)
        self.pixel_readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.message = label(TEXT["preview_help"], size=11, role="secondary")
        self.message.setWordWrap(True)
        self.message.setMinimumWidth(0)
        # Loading/error copy must not move a retained image or change its zoom.
        self.message.setFixedHeight(self.message.fontMetrics().lineSpacing()*LAYOUT.viewer_message_lines)
        self.message.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        metadata = QHBoxLayout()
        metadata.setSpacing(SPACE.lg)
        metadata.addWidget(self.metadata, 1)
        metadata.addWidget(self.comparison_status, 1)
        metadata.addWidget(self.pixel_readout, 1)
        column.addLayout(metadata)
        column.addWidget(self.message)
        self.viewport.pixel_hovered.connect(self._show_pixel)
        self._compact = None
        self._update_view_controls()

    def hasHeightForWidth(self) -> bool:
        # The wrapped captions would make the panel's minimum follow the image
        # frame's preferred height; on desktop the frame absorbs spare height.
        return bool(self._compact) and super().hasHeightForWidth()

    def set_compact(self, compact: bool) -> None:
        if self._compact == compact:
            return
        self._compact = compact
        self.layout().setContentsMargins(SPACE.md, SPACE.md, SPACE.md, SPACE.sm)
        self.layout().setSpacing(SPACE.xs if compact else SPACE.sm)
        height = LAYOUT.compact_viewport_min_height if compact else LAYOUT.viewport_min_height
        self.viewport.setMinimumHeight(height)
        lines = LAYOUT.compact_viewer_message_lines if compact else LAYOUT.viewer_message_lines
        # Fixed heights: changing status copy (e.g. turning on comparison) must
        # never resize the canvas and move the image.
        for status in (self.metadata, self.message, self.comparison_status, self.pixel_readout):
            status.setFixedHeight(status.fontMetrics().lineSpacing()*lines)
        self.updateGeometry()

    def set_open_action_host(self, host: QHBoxLayout, handler: Callable[[], None]) -> None:
        """Place the existing load action in the shell and keep its busy state."""
        if handler != self._open_action_handler:
            self.load_button.clicked.disconnect(self._open_action_handler)
            self.load_button.clicked.connect(handler)
            self._open_action_handler = handler
        self._open_action_host = host
        if not hasattr(self, "browse_button"):
            self.browse_button = action(TEXT["browse_image"], primary=True)
            self.browse_button.setIcon(make_icon("upload", COLORS.on_primary))
            self.browse_button.clicked.connect(self.load_button.click)
            self.browse_button.setEnabled(self.load_button.isEnabled())
            self.loading_changed.connect(self.browse_button.setDisabled)
            self.viewport.empty_actions.insertWidget(0, self.browse_button)
        self.viewport.empty_actions.removeWidget(self.load_button)
        self.header.removeWidget(self.load_button)
        host.addWidget(self.load_button)
        self.load_button.show()
        self.viewport.refresh_empty_layout()

    @staticmethod
    def _view_button(key: str, icon: str | None = None) -> QToolButton:
        button = QToolButton()
        button.setProperty("control", "viewer")
        button.setMinimumSize(LAYOUT.tool_min_size, LAYOUT.tool_min_size)
        button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        name_key = {"actual_size": "actual_size_short", "compare_help": "compare_short"}.get(key, key)
        button.setAccessibleName(TEXT[name_key])
        button.setAccessibleDescription(TEXT[key])
        button.setToolTip(TEXT[key])
        if icon is not None:
            button.setIcon(make_icon(icon, COLORS.text_secondary))
        return button

    def _update_view_controls(self) -> None:
        loaded, zoom = self.viewport.image_loaded, self.viewport.zoom_factor
        self.toolbar_widget.show()
        ready = self.viewport.restoration_result is not None
        self.compare_button.setEnabled(ready)
        blocked = self.compare_button.blockSignals(True)
        self.compare_button.setChecked(self.viewport.comparison_active)
        self.compare_button.blockSignals(blocked)
        self.compare_button.setToolTip(TEXT["compare_help"] if ready else TEXT["result_pending"])
        self.export_button.setEnabled(ready)
        self.export_button.setToolTip(TEXT["export_pdf"] if ready else TEXT["export_pending"])
        self.compare_button.setAccessibleDescription(TEXT["compare_help"] + " · "
                                                     + TEXT["result_ready" if ready else "result_pending"])
        self.comparison_status.setText(TEXT["comparison_active"] if self.viewport.comparison_active
                                       else TEXT["result_ready" if ready else "result_pending"])
        self.zoom_out_button.setEnabled(loaded and zoom > self.viewport.MIN_ZOOM + 1e-9)
        self.zoom_in_button.setEnabled(loaded and zoom < self.viewport.MAX_ZOOM - 1e-9)
        self.actual_size_button.setEnabled(loaded)
        self.fit_button.setEnabled(loaded)
        self.fit_button.setChecked(loaded and self.viewport.is_fit_mode)
        self.actual_size_button.setChecked(loaded and not self.viewport.is_fit_mode and abs(zoom-1) < 1e-9)
        for button in (self.zoom_out_button, self.zoom_in_button, self.actual_size_button,
                       self.fit_button, self.compare_button, self.export_button):
            button.setCursor(Qt.CursorShape.PointingHandCursor if button.isEnabled()
                             else Qt.CursorShape.ArrowCursor)
        percentage = f"{zoom*100:.1f}".rstrip("0").rstrip(".")
        self.zoom_label.setText(percentage + "%" if loaded else "—")

    def _layout_toolbar(self) -> None:
        # Reserve the toolbar's own row: floating material never covers pixels.
        compact = self.width() < 600
        self.compare_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly if compact
                                               else Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.fit_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly if compact
                                          else Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

    def set_focus_mode(self, focused: bool) -> None:
        focused = bool(focused)
        blocked = self.focus_button.blockSignals(True)
        self.focus_button.setChecked(focused)
        self.focus_button.blockSignals(blocked)
        text = TEXT["focus_restore" if focused else "focus_expand"]
        self.focus_button.setAccessibleName(text)
        self.focus_button.setToolTip(text)
        self.focus_button.setIcon(make_icon("collapse" if focused else "expand", COLORS.text_secondary))

    @Slot(object)
    def _show_pixel(self, sample: tuple[int, int, int] | None) -> None:
        if sample is None:
            self.pixel_readout.setText(TEXT["pixel_empty"])
        else:
            x, y, value = sample
            self.pixel_readout.setText(f"X {x} · Y {y} · Gray {value}")

    def choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, TEXT["choose_image"], "", TEXT["image_filter"])
        if path:
            self.load_image(path)

    def load_image(self, path: str | Path) -> bool:
        """Schedule at most one decode; completion is signaled on the GUI thread."""
        if self._task is not None:
            return False
        self._task = PreviewTask(path)
        self._task.signals.completed.connect(self._complete_load, Qt.ConnectionType.QueuedConnection)
        self._idle_load_icon = self.load_button.icon()
        self.load_button.setIcon(self._loading_icon)
        self.load_button.setEnabled(False)
        self.load_button.setText(TEXT["loading"])
        self.load_button.setAccessibleName(TEXT["loading"])
        self.load_button.setCursor(Qt.CursorShape.WaitCursor)
        self.progress.show()
        self._set_message(TEXT["loading"])
        self.loading_changed.emit(True)
        self.activity.emit(TEXT["loading"])
        QThreadPool.globalInstance().start(self._task)
        return True

    @Slot(object, str)
    def _complete_load(self, image: np.ndarray | None, error: str) -> None:
        source = self._task.path if self._task is not None else None
        self._task = None
        self.load_button.setEnabled(True)
        self.load_button.setText(TEXT["load"])
        self.load_button.setIcon(self._idle_load_icon)
        self.load_button.setAccessibleName(TEXT["load"])
        self.load_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.progress.hide()
        try:
            if image is None:
                raise ValueError(error)
            self.viewport.set_image(image)
            self.viewport.source_path = Path(source) if source else None
        except (OSError, ValueError, TypeError, MemoryError):
            # Keep the previous preview on failure; no paths or biometric data in logs.
            self._set_message(TEXT["load_failed"] + " " + TEXT["load_limit"], error=True)
            self.loading_changed.emit(False)
            self.activity.emit(TEXT["load_failed"])
            self.load_finished.emit(False)
            return
        height, width = image.shape
        if self._open_action_host is None:
            self.viewport.empty_actions.removeWidget(self.load_button)
            self.header.addWidget(self.load_button)
            self.load_button.show()
        self.metadata.setText(f"{TEXT['original']} · {width} × {height} px")
        self._set_message(TEXT["preview_help"])
        self.loading_changed.emit(False)
        self.activity.emit(f"{TEXT['loaded']} · {width} × {height} px")
        self.load_finished.emit(True)

    def _set_message(self, text: str, *, error: bool = False) -> None:
        self.message.setText(text)
        self.message.setToolTip(text)
        self.message.setProperty("role", "error" if error else "secondary")
        self.message.style().unpolish(self.message)
        self.message.style().polish(self.message)

    @staticmethod
    def _drop_path(event) -> str | None:
        urls = event.mimeData().urls()
        return urls[0].toLocalFile() if len(urls) == 1 and urls[0].isLocalFile() else None

    def dragEnterEvent(self, event):
        if self._task is None and self._drop_path(event):
            self.viewport.drop_active = True
            self.viewport.update()
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self.viewport.drop_active = False
        self.viewport.update()
        event.accept()

    def dropEvent(self, event):
        self.viewport.drop_active = False
        self.viewport.update()
        path = self._drop_path(event)
        if path and self.load_image(path):
            event.acceptProposedAction()
        else:
            event.ignore()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "compare_button"):
            self._layout_toolbar()
