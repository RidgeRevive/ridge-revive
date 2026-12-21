"""Restoration page: what the restorer actually changed in the current result.

Every figure is direct arithmetic on the RestorationResult (original pixels,
restored pixels and the two exclusion masks); nothing is estimated here.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QGridLayout, QHBoxLayout, QMenu, QPushButton, QSizePolicy, QStackedWidget, QToolButton,
    QVBoxLayout, QWidget,
)

from src.app.pages.quality_page import HeatmapView
from src.app.text import DAMAGE_LABELS, SEVERITY_LABELS, TEXT
from src.app.theme import COLORS, LAYOUT, SPACE, TYPE
from src.app.widgets.primitives import Card, action, label
from src.common.contracts import RestorationResult

# Overlay inks for the exclusions view (RGB).
REQUEST_EXCLUDED = (96, 116, 160)
ADDED_EXCLUDED = (214, 48, 49)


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


class RestorationPage(QWidget):
    workspace_requested = Signal()
    export_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._result = None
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
        content.addWidget(self.summary_card)

        self.view_card = Card()
        card = QVBoxLayout(self.view_card)
        card.setContentsMargins(SPACE.panel, SPACE.lg, SPACE.panel, SPACE.lg)
        card.setSpacing(SPACE.sm)
        tabs_row = QHBoxLayout()
        tabs_row.setSpacing(SPACE.xs)
        self.tab_group = QButtonGroup(self)
        self.tabs = {}
        for index, key in enumerate(("restoration_tab_compare", "restoration_tab_difference",
                                     "restoration_tab_exclusions")):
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
        card.addLayout(tabs_row)
        self.stack = QStackedWidget()
        card.addWidget(self.stack, 1)

        compare = QWidget()
        views = QHBoxLayout(compare)
        views.setContentsMargins(0, 0, 0, 0)
        views.setSpacing(SPACE.lg)
        self.before_view = HeatmapView(TEXT["heatmap_before"])
        self.after_view = HeatmapView(TEXT["heatmap_after"])
        views.addWidget(self.before_view, 1)
        views.addWidget(self.after_view, 1)
        self.stack.addWidget(compare)

        self.difference_view = HeatmapView(TEXT["restoration_difference_caption"])
        self.stack.addWidget(self.difference_view)
        self.exclusions_view = HeatmapView(TEXT["restoration_exclusions_caption"])
        self.stack.addWidget(self.exclusions_view)

        self.legend = label("", size=TYPE.caption, role="secondary")
        self.legend.setWordWrap(True)
        card.addWidget(self.legend)
        self.tab_group.idClicked.connect(self._show_tab)
        self.tabs["restoration_tab_compare"].setChecked(True)
        content.addWidget(self.view_card, 1)
        column.addWidget(self.content, 1)
        self.set_result(None)

    @property
    def result(self):
        return self._result

    def _show_tab(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        self.legend.setText(TEXT[("restoration_legend_compare", "restoration_legend_difference",
                                  "restoration_legend_exclusions")[index]].format(
            peak=self.summary.max_change if self.summary else 0))

    def set_result(self, result, features=None) -> None:
        self._result = result
        self.empty_card.setVisible(result is None)
        self.content.setVisible(result is not None)
        if result is None:
            self.summary = None
            for view in (self.before_view, self.after_view, self.difference_view, self.exclusions_view):
                view.set_overlay(None)
            return
        restoration = result.restoration
        request = restoration.request
        summary = self.summary = summarize(restoration)
        self.labels_note.setText(TEXT["quality_labels"].format(
            damage=DAMAGE_LABELS[request.damage_type.value], severity=SEVERITY_LABELS[request.severity.value]))
        self.method.setText(TEXT["restoration_method_" + request.damage_type.value])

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
        self.unchanged_note.setText("" if summary.changed else TEXT["restoration_unchanged"])
        self.unchanged_note.setVisible(not summary.changed)

        self.before_view.set_overlay(_rgb(request.image))
        self.after_view.set_overlay(_rgb(restoration.restored))
        self.difference_view.set_overlay(difference_overlay(restoration),
                                         TEXT["restoration_peak"].format(peak=summary.max_change))
        self.exclusions_view.set_overlay(exclusions_overlay(restoration))
        self._show_tab(self.stack.currentIndex())
