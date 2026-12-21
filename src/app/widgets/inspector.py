"""Source details and a vertical analysis ledger for the right-hand column."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QToolButton, QVBoxLayout

from src.app.text import TEXT
from src.app.theme import LAYOUT, SPACE, TYPE
from src.app.widgets.gauge import RadialGauge
from src.app.analysis_readout import AnalysisReadout
from src.app.widgets.detail_view import PixelDetailView
from src.app.widgets.icons import make_icon
from src.app.widgets.primitives import Card, label


class QualityInspector(Card):
    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.setMinimumWidth(LAYOUT.compact_inspector_width)

        self.source_panel = Card(self)
        self.source_panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.source_panel.setMinimumWidth(LAYOUT.compact_inspector_width)
        source_column = QVBoxLayout(self.source_panel)
        source_column.setContentsMargins(SPACE.lg, SPACE.lg, SPACE.lg, SPACE.lg)
        source_column.setSpacing(SPACE.sm)
        heading = QHBoxLayout()
        heading.addWidget(label(TEXT["detail_title"], size=TYPE.subheading, bold=True), 1)
        self.detail_center_button = QToolButton()
        self.detail_center_button.setProperty("control", "viewer")
        self.detail_center_button.setMinimumSize(LAYOUT.tool_min_size, LAYOUT.tool_min_size)
        self.detail_center_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.detail_center_button.setIcon(make_icon("fit"))
        self.detail_center_button.setAccessibleName(TEXT["detail_center"])
        self.detail_center_button.setAccessibleDescription(TEXT["detail_select"])
        self.detail_center_button.setToolTip(TEXT["detail_select"])
        self.detail_center_button.setEnabled(False)
        heading.addWidget(self.detail_center_button)
        source_column.addLayout(heading)
        self.detail_view = PixelDetailView()
        source_column.addWidget(self.detail_view)
        self.detail_coordinates = label("—", size=TYPE.small, role="secondary")
        self.detail_coordinates.setWordWrap(True)
        self.detail_coordinates.setFixedHeight(self.detail_coordinates.fontMetrics().lineSpacing()*2)
        self.detail_coordinates.setAccessibleName(TEXT["detail_title"])
        self.detail_coordinates.setToolTip(TEXT["detail_select"])
        source_column.addWidget(self.detail_coordinates)
        facts = QVBoxLayout()
        facts.setSpacing(SPACE.xs)
        self.dimensions = label("—", size=TYPE.body, bold=True)
        self.pixels = label("—", size=TYPE.body, bold=True)
        self.format = label("—", size=TYPE.caption)
        for key, value in (("dimensions", self.dimensions), ("pixel_count", self.pixels),
                           ("preview_format", self.format)):
            row = QHBoxLayout()
            row.setSpacing(SPACE.sm)
            caption = label(TEXT[key], size=TYPE.caption, role="secondary")
            caption.setMinimumWidth(0)
            caption.setWordWrap(True)
            value.setAccessibleName(TEXT[key])
            value.setMinimumWidth(0)
            value.setWordWrap(False)
            value.setFixedHeight(value.fontMetrics().lineSpacing())
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row.addWidget(caption, 2)
            row.addWidget(value, 3)
            facts.addLayout(row)
        source_column.addLayout(facts)
        self.source_note = label("", size=TYPE.caption, role="secondary")
        self.source_note.setWordWrap(True)
        self.source_note.setFixedHeight(self.source_note.fontMetrics().lineSpacing()*2)
        source_column.addWidget(self.source_note)

        column = QVBoxLayout(self)
        column.setContentsMargins(SPACE.lg, SPACE.lg, SPACE.lg, SPACE.lg)
        column.setSpacing(SPACE.sm)
        column.addWidget(label(TEXT["analysis_title"], size=TYPE.subheading, bold=True))
        self.gauges = {}
        for key in ("quality_score", "matching_coverage", "analysis_coverage"):
            gauge = RadialGauge(TEXT[key], compact=True)
            gauge.unit = "" if key == "quality_score" else "%"
            gauge.set_status(TEXT["analysis_pending"])
            gauge.setMinimumHeight(LAYOUT.analysis_row_height)
            self.gauges[key] = gauge
            column.addWidget(gauge)
        self.analysis_note = label(TEXT["analysis_note"], size=TYPE.caption, role="secondary")
        self.analysis_note.setWordWrap(True)
        self.analysis_note.setFixedHeight(self.analysis_note.fontMetrics().lineSpacing()*2)
        column.addWidget(self.analysis_note)

    def show_source(self, width: int, height: int) -> None:
        self.dimensions.setText(f"{width} × {height} px")
        self.dimensions.setToolTip(f"{width} × {height} px")
        self.source_note.setText(TEXT["image_loaded_note"])
        self.pixels.setText(f"{width*height:,}")
        self.pixels.setToolTip(self.pixels.text())
        self.format.setText(TEXT["grayscale"])
        self.format.setToolTip(self.format.text())
        self.analysis_note.setText(TEXT["analysis_note"])
        for gauge in self.gauges.values():
            gauge.set_value(None)
            gauge.set_status(TEXT["analysis_pending"])

    def set_source_image(self, image) -> None:
        self.detail_view.set_source(image)
        self.detail_center_button.setEnabled(image is not None)
        self.detail_center_button.setCursor(Qt.CursorShape.PointingHandCursor if image is not None
                                           else Qt.CursorShape.ArrowCursor)
        self.detail_coordinates.setText("—")
        if image is None:
            for value in (self.dimensions, self.pixels, self.format):
                value.setText("—")
                value.setToolTip("")
            self.source_note.setText("")
            self.reset_analysis()
        else:
            height, width = image.shape
            self.show_source(width, height)

    def set_detail_region(self, region) -> None:
        self.detail_view.set_region(region)
        self.detail_coordinates.setText(self.detail_view.accessibleDescription()
                                        if not self.detail_view.region.isEmpty() else "—")

    def reset_analysis(self) -> None:
        self.analysis_note.setText(TEXT["analysis_note"])
        for gauge in self.gauges.values():
            gauge.set_value(None)
            gauge.set_status(TEXT["analysis_pending"])

    def show_analysis(self, readout: AnalysisReadout) -> None:
        for gauge, value, status in zip(self.gauges.values(), readout.values, readout.statuses):
            gauge.set_value(value)
            gauge.set_status(status)
        self.analysis_note.setText(readout.summary)

    def set_load_failed(self) -> None:
        self.source_note.setText(TEXT["detail_failed_previous"] if self.detail_view.source_image is not None
                                 else TEXT["detail_failed_empty"])

    def set_busy(self, busy: bool) -> None:
        if busy:
            self.source_note.setText(TEXT["detail_loading_previous"] if self.detail_view.source_image is not None
                                     else TEXT["loading"])
        else:
            self.source_note.setText("" if self.dimensions.text() == "—"
                                     else TEXT["image_loaded_note"])

    def set_dense(self, dense: bool) -> None:
        vertical = SPACE.md if dense else SPACE.lg
        for panel in (self, self.source_panel):
            panel.layout().setSpacing(SPACE.xs if dense else SPACE.sm)
            panel.layout().setContentsMargins(SPACE.lg, vertical, SPACE.lg, vertical)
        height = LAYOUT.compact_analysis_row_height if dense else LAYOUT.analysis_row_height
        for gauge in self.gauges.values():
            gauge.setMinimumHeight(height)
        self.detail_view.setFixedHeight(LAYOUT.detail_compact_view_height if dense else LAYOUT.detail_view_height)
