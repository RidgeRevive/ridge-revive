"""Quality analysis page: before/after metrics and block heatmaps of a real result.

Every number shown comes from the IntegrationResult produced by the shared
pipeline; this page computes no score of its own.
"""
from math import cos, isfinite, sin

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QGridLayout, QHBoxLayout, QPushButton, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from src.app.text import TEXT
from src.app.theme import COLORS, SPACE, TYPE, color, font
from src.app.widgets.primitives import Card, action, label
from src.integration.models import Availability, IntegrationResult

# Metric key, label key, higher-is-better, format.
METRICS = (
    ("score", "quality_metric_score", True, "{:.1f}"),
    ("ridge_clarity", "quality_metric_clarity", True, "{:.3f}"),
    ("sharpness", "quality_metric_sharpness", True, "{:.1f}"),
    ("contrast", "quality_metric_contrast", True, "{:.3f}"),
    ("noise_sigma", "quality_metric_noise", False, "{:.2f}"),
)


def _finite(value) -> bool:
    return value is not None and isfinite(float(value))


class HeatmapView(QWidget):
    """Aspect-fit RGB overlay with its caption and mean block score."""

    def __init__(self, caption: str, parent=None):
        super().__init__(parent)
        self.caption = caption
        self.detail = ""
        self._image = QImage()
        self.setMinimumSize(160, 160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_overlay(self, rgb: np.ndarray | None, detail: str = "") -> None:
        self.detail = detail
        if rgb is None:
            self._image = QImage()
        else:
            rgb = np.ascontiguousarray(rgb, np.uint8)
            height, width, _ = rgb.shape
            self._image = QImage(rgb.data, width, height, width*3, QImage.Format.Format_RGB888).copy()
        self.update()

    @property
    def has_image(self) -> bool:
        return not self._image.isNull()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(font(TYPE.body, bold=True))
        painter.setPen(color(COLORS.text))
        title = QRectF(0, 0, self.width(), 24)
        painter.drawText(title, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.caption)
        painter.setFont(font(TYPE.caption))
        painter.setPen(color(COLORS.text_secondary))
        painter.drawText(title, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self.detail)
        area = QRectF(0, 30, self.width(), self.height()-30)
        painter.setBrush(color(COLORS.canvas))
        painter.setPen(QPen(color(COLORS.surface_border), 1))
        painter.drawRoundedRect(area.adjusted(.5, .5, -.5, -.5), 12, 12)
        if self._image.isNull():
            return
        scale = min(area.width()/self._image.width(), area.height()/self._image.height())
        width, height = self._image.width()*scale, self._image.height()*scale
        target = QRectF(area.center().x()-width/2, area.center().y()-height/2, width, height)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, scale < 1)
        painter.drawImage(target, self._image)


ENDING_INK, BIFURCATION_INK = "#0FA3C2", "#B03BD6"


class MinutiaeView(QWidget):
    """A grayscale image with its detected minutiae, drawn in screen pixels.

    Endings are circles and bifurcations squares; a short tick shows the
    orientation. The composite is cached per widget size.
    """

    def __init__(self, caption: str, parent=None):
        super().__init__(parent)
        self.caption = caption
        self.detail = ""
        self._image = QImage()
        self._points: tuple = ()
        self._cache = QPixmap()
        self._cache_key = None
        self.dense = False
        self.setMinimumSize(160, 160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_features(self, gray: np.ndarray | None, minutiae: tuple = (), detail: str = "") -> None:
        self.detail = detail
        self._points = tuple(minutiae)
        if gray is None:
            self._image = QImage()
        else:
            gray = np.ascontiguousarray(gray, np.uint8)
            height, width = gray.shape
            self._image = QImage(gray.data, width, height, width, QImage.Format.Format_Grayscale8).copy()
        self._cache_key = None
        self.update()

    @property
    def marker_count(self) -> int:
        return len(self._points)

    def _area(self) -> QRectF:
        return QRectF(0, 30, self.width(), self.height()-30)

    def _render(self) -> None:
        ratio = self.devicePixelRatioF()
        area = self._area()
        self._cache = QPixmap(max(1, round(area.width()*ratio)), max(1, round(area.height()*ratio)))
        self._cache.setDevicePixelRatio(ratio)
        self._cache.fill(Qt.GlobalColor.transparent)
        if self._image.isNull():
            return
        painter = QPainter(self._cache)
        scale = min(area.width()/self._image.width(), area.height()/self._image.height())
        width, height = self._image.width()*scale, self._image.height()*scale
        left, top = (area.width()-width)/2, (area.height()-height)/2
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, scale < 1)
        painter.drawImage(QRectF(left, top, width, height), self._image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # Marker size follows density so thousands of detections stay readable.
        self.dense = len(self._points) > max(1.0, width*height)/900
        radius = 1.4 if self.dense else max(2.5, min(5.0, 4*scale))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for kind, ink in (("ending", ENDING_INK), ("bifurcation", BIFURCATION_INK)):
            pen_color = QColor(ink)
            if self.dense:
                pen_color.setAlpha(190)
            painter.setPen(QPen(pen_color, 1.0 if self.dense else 1.3))
            for point in self._points:
                if point.kind.value != kind:
                    continue
                center = QPointF(left+(point.x+.5)*scale, top+(point.y+.5)*scale)
                if kind == "ending":
                    painter.drawEllipse(center, radius, radius)
                else:
                    painter.drawRect(QRectF(center.x()-radius, center.y()-radius, radius*2, radius*2))
                if not self.dense:
                    tip = center+QPointF(cos(point.orientation), sin(point.orientation))*radius*2.2
                    painter.drawLine(center, tip)
        painter.end()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(font(TYPE.body, bold=True))
        painter.setPen(color(COLORS.text))
        title = QRectF(0, 0, self.width(), 24)
        painter.drawText(title, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.caption)
        painter.setFont(font(TYPE.caption))
        painter.setPen(color(COLORS.text_secondary))
        painter.drawText(title, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self.detail)
        area = self._area()
        painter.setBrush(color(COLORS.canvas))
        painter.setPen(QPen(color(COLORS.surface_border), 1))
        painter.drawRoundedRect(area.adjusted(.5, .5, -.5, -.5), 12, 12)
        key = (self.width(), self.height(), self.devicePixelRatioF())
        if self._cache_key != key:
            self._render()
            self._cache_key = key
        painter.drawPixmap(area.topLeft(), self._cache)


class HeatmapLegend(QWidget):
    """The pipeline's red-yellow-green scale, plus the gray of unscored blocks."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(34)
        self.low, self.high = "0", "1"

    def set_range(self, low: str, high: str) -> None:
        self.low, self.high = low, high
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bar = QRectF(0, 2, min(self.width()*.55, 360), 12)
        gradient = QLinearGradient(bar.topLeft(), bar.topRight())
        for stop, ink in ((0, "#A50026"), (.25, "#F46D43"), (.5, "#FFFFBF"), (.75, "#66BD63"), (1, "#006837")):
            gradient.setColorAt(stop, QColor(ink))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(gradient)
        painter.drawRoundedRect(bar, 6, 6)
        painter.setFont(font(TYPE.small))
        painter.setPen(color(COLORS.text_secondary))
        below = QRectF(bar.left(), bar.bottom()+4, bar.width(), 18)
        painter.drawText(below, Qt.AlignmentFlag.AlignLeft, TEXT["heatmap_poor"].format(value=self.low))
        painter.drawText(below, Qt.AlignmentFlag.AlignRight, TEXT["heatmap_good"].format(value=self.high))
        swatch = QRectF(bar.right()+24, 2, 12, 12)
        painter.setBrush(QColor(128, 128, 128))
        painter.drawRoundedRect(swatch, 3, 3)
        painter.setPen(color(COLORS.text_secondary))
        painter.drawText(QRectF(swatch.right()+8, 0, self.width()-swatch.right()-8, 16),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, TEXT["heatmap_unscored"])


class QualityPage(QWidget):
    workspace_requested = Signal()
    next_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._result: IntegrationResult | None = None
        # Set by the window when a matcher is connected. The pipeline's
        # matching_status then says whether this result can be matched.
        self.matching_available = False
        column = QVBoxLayout(self)
        column.setContentsMargins(24, SPACE.sm, 24, SPACE.sm)
        column.setSpacing(SPACE.md)

        # Empty state: a compact card at the top listing the steps and what
        # this page will show, instead of a full-height blank card.
        self.empty_card = Card()
        self.empty_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        empty = QVBoxLayout(self.empty_card)
        empty.setContentsMargins(SPACE.xl, SPACE.xl, SPACE.xl, SPACE.xl)
        empty.setSpacing(SPACE.md)
        empty.addWidget(label(TEXT["quality_empty_title"], size=TYPE.subheading, bold=True))
        hint = label(TEXT["quality_empty_hint"], role="secondary")
        hint.setWordWrap(True)
        empty.addWidget(hint)
        steps = QGridLayout()
        steps.setHorizontalSpacing(SPACE.md)
        steps.setVerticalSpacing(SPACE.sm)
        for index, key in enumerate(("quality_step_open", "quality_step_mask", "quality_step_restore")):
            badge = label(str(index+1), size=TYPE.caption, bold=True)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setFixedSize(26, 26)
            badge.setStyleSheet(f"background: {COLORS.secondary}; color: {COLORS.blue}; border-radius: 13px;")
            steps.addWidget(badge, index, 0)
            steps.addWidget(label(TEXT[key]), index, 1)
        steps.setColumnStretch(1, 1)
        empty.addLayout(steps)
        empty.addSpacing(SPACE.sm)
        empty.addWidget(label(TEXT["quality_empty_shows"], size=TYPE.caption, bold=True))
        shows = label(TEXT["quality_empty_list"], size=TYPE.caption, role="secondary")
        shows.setWordWrap(True)
        empty.addWidget(shows)
        empty.addSpacing(SPACE.sm)
        self.empty_button = action(TEXT["quality_back"], primary=True)
        self.empty_button.clicked.connect(self.workspace_requested)
        row = QHBoxLayout()
        row.addWidget(self.empty_button)
        row.addStretch()
        empty.addLayout(row)
        column.addWidget(self.empty_card, 0, Qt.AlignmentFlag.AlignTop)

        self.content = QWidget()
        content = QHBoxLayout(self.content)
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(SPACE.lg)

        self.metrics_card = Card()
        self.metrics_card.setFixedWidth(430)
        metrics = QVBoxLayout(self.metrics_card)
        metrics.setContentsMargins(SPACE.panel, SPACE.lg, SPACE.panel, SPACE.lg)
        metrics.setSpacing(SPACE.sm)
        metrics.addWidget(label(TEXT["quality_metrics_title"], size=TYPE.subheading, bold=True))
        self.labels_note = label("", size=TYPE.caption, role="secondary")
        self.labels_note.setWordWrap(True)
        metrics.addWidget(self.labels_note)
        grid = QGridLayout()
        grid.setHorizontalSpacing(SPACE.md)
        grid.setVerticalSpacing(SPACE.sm)
        for col, key in enumerate(("quality_col_metric", "quality_col_before", "quality_col_after",
                                   "quality_col_change")):
            head = label(TEXT[key], size=TYPE.caption, bold=True, role="secondary")
            if col:
                head.setAlignment(Qt.AlignmentFlag.AlignRight)
            grid.addWidget(head, 0, col)
        self.cells: dict[str, tuple] = {}
        for row_index, (key, label_key, _, _) in enumerate(METRICS, start=1):
            name = label(TEXT[label_key], size=TYPE.body)
            if key == "sharpness":
                name.setToolTip(TEXT["quality_sharpness_help"])
            cells = tuple(label("—", size=TYPE.body, bold=col == 2) for col in range(3))
            grid.addWidget(name, row_index, 0)
            for col, cell in enumerate(cells, start=1):
                cell.setAlignment(Qt.AlignmentFlag.AlignRight)
                grid.addWidget(cell, row_index, col)
            self.cells[key] = cells
        grid.setColumnStretch(0, 1)
        metrics.addLayout(grid)
        # Shown only when sharpness dropped while noise also dropped.
        self.sharpness_note = label(TEXT["quality_sharpness_note"], size=TYPE.small, role="secondary")
        self.sharpness_note.setWordWrap(True)
        self.sharpness_note.setToolTip(TEXT["quality_sharpness_help"])
        self.sharpness_note.hide()
        metrics.addWidget(self.sharpness_note)
        metrics.addSpacing(SPACE.sm)
        coverage = QGridLayout()
        coverage.setVerticalSpacing(SPACE.xs)
        self.verified = label("—", bold=True)
        self.analysis = label("—", bold=True)
        for row_index, (key, value) in enumerate((("quality_verified", self.verified),
                                                  ("quality_analysis", self.analysis))):
            coverage.addWidget(label(TEXT[key], size=TYPE.caption, role="secondary"), row_index, 0)
            value.setAlignment(Qt.AlignmentFlag.AlignRight)
            coverage.addWidget(value, row_index, 1)
        metrics.addLayout(coverage)
        metrics.addSpacing(SPACE.sm)
        metrics.addWidget(label(TEXT["quality_notes"], size=TYPE.caption, bold=True))
        self.notes = label("", size=TYPE.caption, role="secondary")
        self.notes.setWordWrap(True)
        self.notes.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        metrics.addWidget(self.notes)
        metrics.addStretch()
        back = action(TEXT["quality_back"])
        back.clicked.connect(self.workspace_requested)
        metrics.addWidget(back)
        self.next_button = action(TEXT["next_matching"], primary=True)
        self.next_button.clicked.connect(self.next_requested)
        self.next_button.hide()
        metrics.addWidget(self.next_button)
        content.addWidget(self.metrics_card)

        self.heatmap_card = Card()
        card = QVBoxLayout(self.heatmap_card)
        card.setContentsMargins(SPACE.panel, SPACE.lg, SPACE.panel, SPACE.lg)
        card.setSpacing(SPACE.sm)
        tabs_row = QHBoxLayout()
        tabs_row.setSpacing(SPACE.xs)
        self.tab_group = QButtonGroup(self)
        self.tab_group.setExclusive(True)
        self.tabs = {}
        for index, key in enumerate(("heatmap_title", "features_title")):
            tab = QPushButton(TEXT[key])
            tab.setCheckable(True)
            tab.setCursor(Qt.CursorShape.PointingHandCursor)
            tab.setStyleSheet(
                f"QPushButton {{ border: 1px solid {COLORS.surface_border}; border-radius: 8px; padding: 6px 16px;"
                f" background: transparent; font-weight: 600; }}"
                f"QPushButton:checked {{ background: {COLORS.blue}; color: {COLORS.on_primary}; border-color: {COLORS.blue}; }}")
            self.tab_group.addButton(tab, index)
            tabs_row.addWidget(tab)
            self.tabs[key] = tab
        tabs_row.addStretch()
        self.heatmap_detail = label("", size=TYPE.caption, role="secondary")
        tabs_row.addWidget(self.heatmap_detail)
        card.addLayout(tabs_row)
        self.stack = QStackedWidget()
        card.addWidget(self.stack, 1)
        heat_page = QWidget()
        heat = QVBoxLayout(heat_page)
        heat.setContentsMargins(0, 0, 0, 0)
        heat.setSpacing(SPACE.sm)
        views = QHBoxLayout()
        views.setSpacing(SPACE.lg)
        self.before_view = HeatmapView(TEXT["heatmap_before"])
        self.after_view = HeatmapView(TEXT["heatmap_after"])
        views.addWidget(self.before_view, 1)
        views.addWidget(self.after_view, 1)
        heat.addLayout(views, 1)
        self.legend = HeatmapLegend()
        heat.addWidget(self.legend)
        self.heatmap_status = label("", size=TYPE.caption, role="secondary")
        self.heatmap_status.setWordWrap(True)
        heat.addWidget(self.heatmap_status)
        self.stack.addWidget(heat_page)
        self.stack.addWidget(self._build_features_page())
        self.tab_group.idClicked.connect(self._show_tab)
        self.tabs["heatmap_title"].setChecked(True)
        content.addWidget(self.heatmap_card, 1)
        column.addWidget(self.content, 1)
        self.set_result(None)

    def _build_features_page(self) -> QWidget:
        page = QWidget()
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(SPACE.sm)
        grid = QGridLayout()
        grid.setHorizontalSpacing(SPACE.xl)
        grid.setVerticalSpacing(SPACE.xs)
        for col, key in enumerate(("quality_col_metric", "quality_col_before", "quality_col_after",
                                   "quality_col_change")):
            head = label(TEXT[key], size=TYPE.caption, bold=True, role="secondary")
            if col:
                head.setAlignment(Qt.AlignmentFlag.AlignRight)
            grid.addWidget(head, 0, col)
        self.feature_cells = {}
        for row, key in enumerate(("endings", "bifurcations", "descriptors", "mean_quality"), start=1):
            grid.addWidget(label(TEXT["features_" + key], size=TYPE.caption), row, 0)
            cells = tuple(label("—", size=TYPE.caption, bold=col == 1) for col in range(3))
            for col, cell in enumerate(cells, start=1):
                cell.setAlignment(Qt.AlignmentFlag.AlignRight)
                grid.addWidget(cell, row, col)
            self.feature_cells[key] = cells
        grid.setColumnStretch(4, 1)
        column.addLayout(grid)
        views = QHBoxLayout()
        views.setSpacing(SPACE.lg)
        self.before_minutiae = MinutiaeView(TEXT["heatmap_before"])
        self.after_minutiae = MinutiaeView(TEXT["heatmap_after"])
        views.addWidget(self.before_minutiae, 1)
        views.addWidget(self.after_minutiae, 1)
        column.addLayout(views, 1)
        legend = QHBoxLayout()
        legend.setSpacing(SPACE.lg)
        for ink, key in ((ENDING_INK, "features_legend_ending"), (BIFURCATION_INK, "features_legend_bifurcation")):
            item = label(TEXT[key], size=TYPE.caption, bold=True)
            item.setStyleSheet(f"color: {ink};")
            legend.addWidget(item)
        legend.addStretch()
        column.addLayout(legend)
        self.features_status = label("", size=TYPE.caption, role="secondary")
        self.features_status.setWordWrap(True)
        column.addWidget(self.features_status)
        return page

    def _show_tab(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        self.heatmap_detail.setVisible(index == 0)

    def _set_features(self, result: IntegrationResult, features) -> None:
        comparison = None if features is None else features.comparison
        if comparison is None:
            for cells in self.feature_cells.values():
                for cell in cells:
                    cell.setText("—")
            self.before_minutiae.set_features(None)
            self.after_minutiae.set_features(None)
            message = (TEXT["features_failed"].format(message=features.message) if features is not None
                       and features.message else TEXT["features_unavailable"])
            self.features_status.setText(message)
            return
        sides = (comparison.before, comparison.after)

        def stats(side):
            endings = sum(point.kind.value == "ending" for point in side.detected)
            bifurcations = len(side.detected)-endings
            quality = (sum(point.quality for point in side.detected)/len(side.detected)
                       if side.detected else None)
            return {"endings": endings, "bifurcations": bifurcations,
                    "descriptors": side.descriptor_count, "mean_quality": quality}

        before, after = (stats(side) for side in sides)
        for key, cells in self.feature_cells.items():
            values = (before[key], after[key])
            fmt = "{:.2f}" if key == "mean_quality" else "{:,}"
            for cell, value in zip(cells, values):
                cell.setText("—" if value is None else fmt.format(value))
            if None in values:
                cells[2].setText("—")
            else:
                delta = values[1]-values[0]
                cells[2].setText(("+" if delta >= 0 else "−") + fmt.format(abs(delta)))
        request = result.restoration.request
        self.before_minutiae.set_features(request.image, sides[0].detected,
                                          TEXT["features_count"].format(count=f"{len(sides[0].detected):,}"))
        self.after_minutiae.set_features(result.restoration.restored, sides[1].detected,
                                         TEXT["features_count"].format(count=f"{len(sides[1].detected):,}"))
        notes = [TEXT["features_help"]]
        if max(len(sides[0].detected), len(sides[1].detected)) > 400:
            notes.append(TEXT["features_dense"])
        if comparison.skip_reason:
            notes.insert(0, comparison.skip_reason)
        self.features_status.setText(" ".join(notes))

    @staticmethod
    def _denoised_sharpness_drop(quality) -> bool:
        if quality is None:
            return False
        values = (quality.before.sharpness, quality.after.sharpness,
                  quality.before.noise_sigma, quality.after.noise_sigma)
        if not all(_finite(value) for value in values):
            return False
        sharp_before, sharp_after, noise_before, noise_after = map(float, values)
        return sharp_after < sharp_before and noise_after < noise_before

    @property
    def result(self) -> IntegrationResult | None:
        return self._result

    def set_result(self, result: IntegrationResult | None, features=None) -> None:
        self._result = result
        self._feature_outcome = features
        self.empty_card.setVisible(result is None)
        self.content.setVisible(result is not None)
        if result is None:
            return
        self._set_features(result, features)
        from src.app.analysis_readout import label_summary
        self.labels_note.setText(label_summary(result))
        quality = result.quality
        for key, _, higher_better, fmt in METRICS:
            before_cell, after_cell, change_cell = self.cells[key]
            before = getattr(quality.before, key) if quality is not None else None
            after = getattr(quality.after, key) if quality is not None else None
            before_cell.setText(fmt.format(before) if _finite(before) else "—")
            after_cell.setText(fmt.format(after) if _finite(after) else "—")
            if _finite(before) and _finite(after):
                delta = float(after)-float(before)
                better = delta > 0 if higher_better else delta < 0
                same = abs(delta) < 1e-9
                change_cell.setText(("+" if delta >= 0 else "−") + fmt.format(abs(delta)))
                ink = COLORS.text_secondary if same else (COLORS.success if better else COLORS.error)
                change_cell.setStyleSheet(f"color: {'#13866A' if ink == COLORS.success else ink};")
            else:
                change_cell.setText("—")
                change_cell.setStyleSheet("")
        self.sharpness_note.setVisible(self._denoised_sharpness_drop(quality))
        self.verified.setText(f"{result.coverage*100:.1f}%")
        self.analysis.setText(f"{result.analysis_coverage*100:.1f}%")
        notes = [result.quality_status.message] if result.quality_status.message else []
        notes += [w for w in result.warnings if w not in notes]
        # The pipeline reports whether this result can be matched; a blocked
        # result keeps its reason, a ready one points to the Matching page.
        if self.matching_available and result.matching_status.state == Availability.AVAILABLE:
            notes.append(TEXT["matching_quality_note"])
        self.notes.setText("\n".join("• " + note for note in notes) or TEXT["quality_no_notes"])

        heatmaps = result.heatmaps
        if heatmaps is None:
            self.before_view.set_overlay(None)
            self.after_view.set_overlay(None)
            self.legend.hide()
            self.heatmap_detail.setText("")
            self.heatmap_status.setText(result.heatmap_status.message or TEXT["heatmap_missing"])
            return

        def mean(scores: np.ndarray) -> str:
            finite = scores[np.isfinite(scores)]
            return TEXT["heatmap_mean"].format(value=f"{finite.mean():.3f}") if finite.size else ""

        self.before_view.set_overlay(heatmaps.before_overlay, mean(heatmaps.before_scores))
        self.after_view.set_overlay(heatmaps.after_overlay, mean(heatmaps.after_scores))
        metric = TEXT["quality_metric_clarity" if heatmaps.metric == "clarity" else "quality_metric_sharpness"]
        self.heatmap_detail.setText(TEXT["heatmap_detail"].format(
            metric=metric, block=heatmaps.block_size))
        self.legend.set_range(f"{heatmaps.vmin:g}", f"{heatmaps.vmax:.3g}")
        self.legend.show()
        self.heatmap_status.setText(result.heatmap_status.message or TEXT["heatmap_help"])
