"""Restoration page: what the restorer actually changed in the current result.

Every figure is direct arithmetic on the RestorationResult (original pixels,
restored pixels and the two exclusion masks); nothing is estimated here.
Separate views show the original, the localized damage (only when a damage
mask exists), the excluded regions, the restored image and the quality
heatmaps. A quality heatmap is never presented as AI damage detection.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QGridLayout, QHBoxLayout, QMenu, QPushButton, QSizePolicy, QStackedWidget, QToolButton,
    QVBoxLayout, QWidget,
)

from src.app.analysis_readout import label_summary
from src.app.pages.quality_page import HeatmapView
from src.app.widgets.compare_slider import CompareSlider
from src.app.text import TEXT
from src.app.theme import COLORS, LAYOUT, SPACE, TYPE
from src.app.widgets.primitives import Card, action, label
from src.common.contracts import DamageType, RestorationResult, Severity

# Overlay inks for the exclusions view (RGB).
REQUEST_EXCLUDED = (96, 116, 160)
ADDED_EXCLUDED = (214, 48, 49)
DAMAGE_INK = (214, 48, 49)

# View order of the tab row; the index is the stack index.
VIEWS = ("original", "damage", "exclusions", "restored", "estimated", "compare", "slider", "quality", "difference")


class _EstimateSignals(QObject):
    finished = Signal(int, object, str, object)


class _EstimateTask(QRunnable):
    def __init__(self, generation: int, image: np.ndarray, mask: np.ndarray | None):
        super().__init__()
        self.generation, self.image, self.mask = generation, image.copy(), None if mask is None else mask.copy()
        self.signals = _EstimateSignals()

    def run(self) -> None:
        try:
            from src.restoration.severe_preview import estimate_severe_blur
            estimate, method, reason = estimate_severe_blur(self.image, self.mask)
            self.signals.finished.emit(self.generation, estimate, method, reason)
        except Exception as error:
            self.signals.finished.emit(self.generation, None, "none", f"Estimate failed ({type(error).__name__}).")


@dataclass(frozen=True)
class RestorationSummary:
    total: int
    changed: int
    mean_change: float | None
    max_change: int
    verified_before: int
    excluded_by_request: int
    added_exclusions: int
    verified_after: int


def summarize(restoration: RestorationResult) -> RestorationSummary:
    original = restoration.request.image.astype(np.int16)
    difference = np.abs(restoration.restored.astype(np.int16) - original)
    changed = difference > 0
    requested = restoration.request.exclusion_mask
    added = restoration.exclusion_mask & ~requested
    count = int(np.count_nonzero(changed))
    return RestorationSummary(
        total=int(original.size),
        changed=count,
        mean_change=float(difference[changed].mean()) if count else None,
        max_change=int(difference.max()),
        verified_before=int(np.count_nonzero(~requested)),
        excluded_by_request=int(np.count_nonzero(requested)),
        added_exclusions=int(np.count_nonzero(added)),
        verified_after=int(np.count_nonzero(~restoration.exclusion_mask)),
    )


def _rgb(gray: np.ndarray) -> np.ndarray:
    return np.repeat(np.asarray(gray, np.uint8)[:, :, None], 3, axis=2)


def method_description(request):
    """Describe the selected policy and show mask size separately from pixel changes."""
    from src.integration.classification import describe_restoration

    if request.damage_type.value != "blur":
        return TEXT["restoration_method_" + request.damage_type.value]
    method = describe_restoration(request).method
    if method == "flat_gap":
        return "No edits. A flat region may be missing. Check Partially missing."
    if method == "none":
        return "No edits. A localized blur mask needs surrounding pixels."
    if request.damage_mask is None:
        return "Blur sharpening · No local mask. Use Edit mask to select the blurred region."
    count = int(request.damage_mask.sum())
    if method == "deblur":
        return (f"Local Gaussian deblur · {count:,} masked pixels. "
                "Estimated detail in the selected region is excluded from feature extraction.")
    return f"Blur sharpening · {count:,} masked pixels. Local Gaussian deblur was not used."


def difference_overlay(restoration: RestorationResult) -> np.ndarray:
    """|restored - original| on an inferno scale; unchanged pixels stay black."""
    difference = np.abs(restoration.restored.astype(np.int16) - restoration.request.image.astype(np.int16))
    peak = int(difference.max())
    scaled = np.zeros(difference.shape, np.uint8) if peak == 0 else (difference*255//peak).astype(np.uint8)
    colored = cv2.applyColorMap(scaled, cv2.COLORMAP_INFERNO)[:, :, ::-1]
    colored[difference == 0] = 0
    return np.ascontiguousarray(colored)


def exclusions_overlay(restoration: RestorationResult) -> np.ndarray:
    """The original image, tinted where the request or the restorer excluded pixels."""
    rgb = _rgb(restoration.request.image).astype(np.float32)
    requested = restoration.request.exclusion_mask
    added = restoration.exclusion_mask & ~requested
    for mask, ink in ((requested, REQUEST_EXCLUDED), (added, ADDED_EXCLUDED)):
        rgb[mask] = rgb[mask]*.45 + np.array(ink, np.float32)*.55
    return np.clip(rgb, 0, 255).astype(np.uint8)


def damage_overlay(image: np.ndarray, damage_mask: np.ndarray) -> np.ndarray:
    """The original image tinted exactly where the damage mask is True."""
    rgb = _rgb(image).astype(np.float32)
    rgb[damage_mask] = rgb[damage_mask]*.4 + np.array(DAMAGE_INK, np.float32)*.6
    return np.clip(rgb, 0, 255).astype(np.uint8)


class RestorationPage(QWidget):
    workspace_requested = Signal()
    next_requested = Signal()
    export_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._result = None
        self._estimate_generation = 0
        self._estimate_method = "none"
        self._estimate_reason = None
        self.summary: RestorationSummary | None = None
        column = QVBoxLayout(self)
        column.setContentsMargins(24, SPACE.sm, 24, SPACE.sm)
        column.setSpacing(SPACE.md)

        self.empty_card = Card()
        self.empty_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        empty = QVBoxLayout(self.empty_card)
        empty.setContentsMargins(SPACE.xl, SPACE.xl, SPACE.xl, SPACE.xl)
        empty.setSpacing(SPACE.md)
        empty.addWidget(label(TEXT["restoration_empty_title"], size=TYPE.subheading, bold=True))
        hint = label(TEXT["restoration_empty_hint"], role="secondary")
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
        shows = label(TEXT["restoration_empty_list"], size=TYPE.caption, role="secondary")
        shows.setWordWrap(True)
        empty.addWidget(shows)
        empty.addSpacing(SPACE.sm)
        self.empty_button = action(TEXT["restoration_open_controls"], primary=True)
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

        self.summary_card = Card()
        self.summary_card.setFixedWidth(430)
        side = QVBoxLayout(self.summary_card)
        side.setContentsMargins(SPACE.panel, SPACE.lg, SPACE.panel, SPACE.lg)
        side.setSpacing(SPACE.sm)
        side.addWidget(label(TEXT["restoration_summary_title"], size=TYPE.subheading, bold=True))
        self.labels_note = label("", size=TYPE.caption, role="secondary")
        side.addWidget(self.labels_note)
        side.addWidget(label(TEXT["restoration_method"], size=TYPE.caption, bold=True))
        self.method = label("", size=TYPE.caption, role="secondary")
        self.method.setWordWrap(True)
        side.addWidget(self.method)
        side.addSpacing(SPACE.sm)
        grid = QGridLayout()
        grid.setHorizontalSpacing(SPACE.md)
        grid.setVerticalSpacing(SPACE.xs)
        self.values: dict[str, object] = {}
        for row_index, key in enumerate(("changed", "mean_change", "max_change", "verified_before",
                                         "excluded_by_request", "added_exclusions", "verified_after")):
            grid.addWidget(label(TEXT["restoration_" + key], size=TYPE.caption, role="secondary"), row_index, 0)
            value = label("—", size=TYPE.caption, bold=True)
            value.setAlignment(Qt.AlignmentFlag.AlignRight)
            grid.addWidget(value, row_index, 1)
            self.values[key] = value
        grid.setColumnStretch(0, 1)
        side.addLayout(grid)
        self.unchanged_note = label("", size=TYPE.caption, role="secondary")
        self.unchanged_note.setWordWrap(True)
        side.addWidget(self.unchanged_note)
        side.addStretch()
        self.export_button = QToolButton()
        self.export_button.setText(TEXT["restoration_export"])
        self.export_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.export_button.setMinimumHeight(LAYOUT.control_min_height)
        self.export_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.export_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.export_button.setCursor(Qt.CursorShape.PointingHandCursor)
        # The label already carries the arrow; hide Qt's second indicator.
        self.export_button.setStyleSheet("QToolButton::menu-indicator { image: none; width: 0; }")
        menu = QMenu(self.export_button)
        for layout, key in (("side_by_side", "export_side_by_side"), ("restored_only", "export_restored")):
            item = menu.addAction(TEXT[key])
            item.triggered.connect(lambda _=False, layout=layout: self.export_requested.emit(layout))
        self.export_button.setMenu(menu)
        side.addWidget(self.export_button)
        self.again_button = action(TEXT["restoration_again"])
        self.again_button.clicked.connect(self.workspace_requested)
        side.addWidget(self.again_button)
        self.next_button = action(TEXT["next_quality"], primary=True)
        self.next_button.clicked.connect(self.next_requested)
        self.next_button.hide()
        side.addWidget(self.next_button)
        content.addWidget(self.summary_card)

        self.view_card = Card()
        card = QVBoxLayout(self.view_card)
        card.setContentsMargins(SPACE.panel, SPACE.lg, SPACE.panel, SPACE.lg)
        card.setSpacing(SPACE.sm)
        # Two rows (single images, then comparisons) so seven tabs fit beside
        # the fixed summary card at laptop widths without horizontal scrolling.
        tabs_row = QGridLayout()
        tabs_row.setHorizontalSpacing(SPACE.xs)
        tabs_row.setVerticalSpacing(SPACE.xs)
        self.tab_group = QButtonGroup(self)
        self.tabs = {}
        for index, key in enumerate("restoration_tab_" + view for view in VIEWS):
            tab = QPushButton(TEXT[key])
            tab.setCheckable(True)
            tab.setCursor(Qt.CursorShape.PointingHandCursor)
            tab.setStyleSheet(
                f"QPushButton {{ border: 1px solid {COLORS.surface_border}; border-radius: 8px; padding: 6px 16px;"
                f" background: transparent; font-weight: 600; }}"
                f"QPushButton:checked {{ background: {COLORS.blue}; color: {COLORS.on_primary}; border-color: {COLORS.blue}; }}")
            self.tab_group.addButton(tab, index)
            tabs_row.addWidget(tab, index // 4, index % 4)
            self.tabs[key] = tab
        tabs_row.setColumnStretch(4, 1)
        card.addLayout(tabs_row)
        self.stack = QStackedWidget()
        card.addWidget(self.stack, 1)

        def pair(left: HeatmapView, right: HeatmapView) -> QWidget:
            widget = QWidget()
            row = QHBoxLayout(widget)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(SPACE.lg)
            row.addWidget(left, 1)
            row.addWidget(right, 1)
            return widget

        self.original_view = HeatmapView(TEXT["restoration_original_caption"])
        self.damage_view = HeatmapView(TEXT["restoration_damage_caption"])
        self.exclusions_view = HeatmapView(TEXT["restoration_exclusions_caption"])
        self.restored_view = HeatmapView(TEXT["restoration_restored_caption"])
        self.estimated_view = HeatmapView(TEXT["restoration_tab_estimated"])
        self.before_view = HeatmapView(TEXT["heatmap_before"])
        self.after_view = HeatmapView(TEXT["heatmap_after"])
        self.quality_before_view = HeatmapView(TEXT["heatmap_before"])
        self.quality_after_view = HeatmapView(TEXT["heatmap_after"])
        self.difference_view = HeatmapView(TEXT["restoration_difference_caption"])
        self.slider_view = CompareSlider()
        for widget in (self.original_view, self.damage_view, self.exclusions_view, self.restored_view,
                       self.estimated_view,
                       pair(self.before_view, self.after_view), self.slider_view,
                       pair(self.quality_before_view, self.quality_after_view), self.difference_view):
            self.stack.addWidget(widget)
        self._legends = dict.fromkeys(VIEWS, "")

        self.legend = label("", size=TYPE.caption, role="secondary")
        self.legend.setWordWrap(True)
        card.addWidget(self.legend)
        self.tab_group.idClicked.connect(self._show_tab)
        self.tabs["restoration_tab_compare"].setChecked(True)
        self.stack.setCurrentIndex(VIEWS.index("compare"))
        content.addWidget(self.view_card, 1)
        column.addWidget(self.content, 1)
        self.set_result(None)

    @property
    def result(self):
        return self._result

    @property
    def current_view(self) -> str:
        return VIEWS[self.stack.currentIndex()]

    def show_view(self, view: str) -> None:
        self.tabs["restoration_tab_" + view].setChecked(True)
        self._show_tab(VIEWS.index(view))

    def _show_tab(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        self.legend.setText(self._legends.get(VIEWS[index], ""))

    def set_result(self, result, features=None) -> None:
        self._result = result
        self.empty_card.setVisible(result is None)
        self.content.setVisible(result is not None)
        self._estimate_generation += 1
        generation = self._estimate_generation
        views = (self.original_view, self.damage_view, self.exclusions_view, self.restored_view,
                 self.estimated_view,
                 self.before_view, self.after_view, self.quality_before_view, self.quality_after_view,
                 self.difference_view)
        if result is None:
            self.summary = None
            for view in views:
                view.set_overlay(None)
            self.slider_view.set_images(None, None)
            self.tabs["restoration_tab_estimated"].setEnabled(False)
            self._legends["estimated"] = ""
            return
        restoration = result.restoration
        request = restoration.request
        summary = self.summary = summarize(restoration)
        self.labels_note.setText(label_summary(result))
        try:
            from src.restoration.adaptive_restorer import learned_model_name
            learned = learned_model_name(request)
        except Exception:
            learned = None
        unrecoverable = (not learned and summary.changed == 0 and request.damage_type == DamageType.BLUR
                         and request.severity == Severity.SEVERE)
        if learned:
            self.method.setText(TEXT["restoration_method_learned"].format(model=learned))
        elif unrecoverable:
            self.method.setText(TEXT["restoration_method_blur_unrecoverable"])
        else:
            self.method.setText(method_description(request))

        def share(count: int) -> str:
            return f"{count:,} ({count/summary.total*100:.1f}%)"

        self.values["changed"].setText(share(summary.changed))
        self.values["mean_change"].setText("—" if summary.mean_change is None
                                           else f"{summary.mean_change:.1f}")
        self.values["max_change"].setText(f"{summary.max_change}")
        self.values["verified_before"].setText(share(summary.verified_before))
        self.values["excluded_by_request"].setText(share(summary.excluded_by_request))
        self.values["added_exclusions"].setText(share(summary.added_exclusions))
        self.values["verified_after"].setText(share(summary.verified_after))
        self.unchanged_note.setText("" if summary.changed else TEXT["restoration_unchanged_severe_blur"
                                                                     if unrecoverable else "restoration_unchanged"])
        self.unchanged_note.setVisible(not summary.changed)

        self.original_view.set_overlay(_rgb(request.image))
        self.restored_view.set_overlay(_rgb(restoration.restored))
        severe = request.damage_type == DamageType.BLUR and request.severity == Severity.SEVERE
        has_mask = request.damage_mask is not None and bool(request.damage_mask.any())
        self.tabs["restoration_tab_estimated"].setEnabled(severe)
        self.estimated_view.set_overlay(None)
        self._estimate_method = "none"
        self._estimate_reason = None if has_mask else TEXT["restoration_estimated_missing"]
        self._legends["estimated"] = (self._estimate_reason or TEXT["restoration_legend_estimated"])
        if severe:
            task = _EstimateTask(generation, request.image, request.damage_mask)
            task.signals.finished.connect(self._estimate_finished)
            QThreadPool.globalInstance().start(task)
        self.before_view.set_overlay(_rgb(request.image))
        self.after_view.set_overlay(_rgb(restoration.restored))
        self.slider_view.set_images(_rgb(request.image), _rgb(restoration.restored))
        self._legends["slider"] = TEXT["slider_help"]
        self.difference_view.set_overlay(difference_overlay(restoration),
                                         TEXT["restoration_peak"].format(peak=summary.max_change))
        self.exclusions_view.set_overlay(exclusions_overlay(restoration))
        self._set_damage_view(result)
        heatmaps = result.heatmaps
        self.quality_before_view.set_overlay(None if heatmaps is None else heatmaps.before_overlay)
        self.quality_after_view.set_overlay(None if heatmaps is None else heatmaps.after_overlay)
        self._legends.update(
            original=TEXT["restoration_legend_original"],
            restored=TEXT["restoration_legend_restored"],
            exclusions=TEXT["restoration_legend_exclusions"],
            compare=TEXT["restoration_legend_compare"],
            difference=TEXT["restoration_legend_difference"].format(peak=summary.max_change),
            quality=TEXT["restoration_legend_quality"] if heatmaps is not None
            else (result.heatmap_status.message or TEXT["restoration_quality_missing"]),
        )
        self._show_tab(self.stack.currentIndex())

    def _estimate_finished(self, generation: int, image, method: str, reason) -> None:
        if generation != self._estimate_generation or self._result is None:
            return
        self._estimate_method, self._estimate_reason = method, reason
        if image is None:
            self.estimated_view.set_overlay(None, reason or TEXT["restoration_estimated_missing"])
            self._legends["estimated"] = reason or TEXT["restoration_estimated_missing"]
            return
        self.estimated_view.set_overlay(_rgb(image), method)
        self._legends["estimated"] = f"{method}. {TEXT['restoration_legend_estimated']}"
        if self.current_view == "estimated":
            self.legend.setText(self._legends["estimated"])

    def _set_damage_view(self, result) -> None:
        """Localized damage only: the request's damage mask, or Person 5's heatmap of it."""
        from src.integration import ClassificationSource, render_damage_heatmap
        from src.integration.classification import localization_status

        request = result.restoration.request
        automatic = result.classification_source == ClassificationSource.AUTOMATIC
        self.damage_view.caption = TEXT["restoration_damage_caption" if automatic
                                        else "restoration_damage_manual_caption"]
        damage_mask = request.damage_mask
        if damage_mask is None or not damage_mask.any():
            status = getattr(result, "localization_status", None)
            if status is None or not status.message:
                status = localization_status(request.damage_type, damage_mask)
            self.damage_view.set_overlay(None, TEXT["localization_unavailable"])
            self._legends["damage"] = TEXT["restoration_legend_damage_missing"].format(message=status.message)
            return
        heatmap = render_damage_heatmap(request.image, damage_mask, request.exclusion_mask)
        if heatmap.overlay is not None:
            self.damage_view.set_overlay(heatmap.overlay)
            self._legends["damage"] = TEXT["restoration_legend_damage_heatmap"]
        else:
            self.damage_view.set_overlay(damage_overlay(request.image, damage_mask))
            self._legends["damage"] = TEXT["restoration_legend_damage"]
