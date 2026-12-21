"""Central image workspace, right detail panels and a bottom preparation console."""
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QStandardPaths, QThreadPool, Signal, Qt
from PySide6.QtWidgets import QBoxLayout, QDialog, QFileDialog, QHBoxLayout, QLayout, QVBoxLayout, QWidget

from src.app.motion import MotionClock
from src.app.state import ModuleAvailability
from src.app import report
from src.app.text import DAMAGE_LABELS, SEVERITY_LABELS, TEXT
from src.app.theme import LAYOUT, SPACE, TYPE
from src.app.widgets.animated_logo import FingerprintGeometry
from src.app.widgets.inspector import QualityInspector
from src.app.widgets.mask_editor import MaskEditorDialog
from src.app.widgets.primitives import label
from src.app.widgets.restoration_console import RestorationControls
from src.app.widgets.viewport import ViewportPanel
from src.app.analysis_readout import read_analysis
from src.common.contracts import DamageType, RestorationRequest
from src.integration.models import Availability, IntegrationError, IntegrationResult


def _frozen(mask: np.ndarray) -> np.ndarray:
    """Read-only boolean snapshot, matching the shared contracts' arrays."""
    return np.frombuffer(np.ascontiguousarray(mask, np.bool_).tobytes(), np.bool_).reshape(mask.shape)


class _RestorationSignals(QObject):
    finished = Signal(object, object, object)
    failed = Signal(object, str)


class FeatureOutcome:
    """Feature extraction for one result: the comparison, or why it is missing."""

    def __init__(self, comparison=None, message: str | None = None):
        self.comparison = comparison
        self.message = message


class _RestorationTask(QRunnable):
    """Run the shared integration pipeline off the GUI thread."""

    def __init__(self, request: RestorationRequest, *, features: bool = False):
        super().__init__()
        self.setAutoDelete(False)
        self.request = request
        self.features = features
        self.signals = _RestorationSignals()

    def _extract(self, result: IntegrationResult) -> FeatureOutcome | None:
        if not self.features:
            return None
        try:
            from src.features import FingerprintFeatureExtractor
            # Uses the restoration result's own exclusions for both images.
            return FeatureOutcome(FingerprintFeatureExtractor().extract(result.restoration))
        except Exception as error:  # Optional stage: keep the restoration result.
            return FeatureOutcome(message=type(error).__name__)

    def run(self) -> None:
        try:
            from src.integration import HeatmapOptions, IntegrationPipeline
            pipeline = IntegrationPipeline()
            try:
                result = pipeline.run(self.request, heatmaps=HeatmapOptions())
            except IntegrationError as error:
                if error.stage != "heatmap":
                    raise
                # Heatmaps are optional; keep the restoration and quality result.
                result = pipeline.run(self.request)
        except IntegrationError as error:
            self.signals.failed.emit(self.request, error.status.message or str(error))
        except Exception as error:  # Dependency text can hold paths; show the type only.
            self.signals.failed.emit(self.request, type(error).__name__)
        else:
            self.signals.finished.emit(self.request, result, self._extract(result))


class CommandCenter(QWidget):
    focus_mode_changed = Signal(bool)
    analysis_changed = Signal(object, object)

    def __init__(self, clock: MotionClock | None = None,
                 geometry: FingerprintGeometry | None = None,
                 modules: ModuleAvailability | None = None):
        super().__init__()
        self._focus_mode = False
        self._integration_result = None
        self._compact = None
        column = QVBoxLayout(self)
        self._column = column
        column.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        column.setSpacing(SPACE.md)
        workspace = QHBoxLayout()
        self._workspace = workspace
        workspace.setSpacing(LAYOUT.workspace_gap)
        # Desktop: the viewer takes the full height on the left, so it stays
        # close to square; the console and both panels share the right column.
        self._main_column = QVBoxLayout()
        self._main_column.setSpacing(SPACE.md)
        self.viewport_panel = ViewportPanel(clock, geometry)
        self._main_column.addWidget(self.viewport_panel, 1)
        workspace.addLayout(self._main_column, 1)

        self.inspector = QualityInspector()
        self.details_panel = self.inspector.source_panel
        self.side_panel = QWidget()
        side_column = QBoxLayout(QBoxLayout.Direction.LeftToRight, self.side_panel)
        self._side_layout = side_column
        side_column.setContentsMargins(0, 0, 0, 0)
        side_column.setSpacing(SPACE.lg)
        side_column.addWidget(self.details_panel, 1)
        side_column.addWidget(self.inspector, 1)
        side_column.setAlignment(self.details_panel, Qt.AlignmentFlag.AlignTop)
        side_column.setAlignment(self.inspector, Qt.AlignmentFlag.AlignTop)

        # A plain layout, not a container widget: moving panels between
        # layouts keeps their parent, so keyboard focus survives a reflow.
        self._right_layout = QVBoxLayout()
        self._right_layout.setContentsMargins(0, 0, 0, 0)
        self._right_layout.setSpacing(SPACE.md)
        workspace.addLayout(self._right_layout)
        self._placement = None
        column.addLayout(workspace, 1)

        self.controls = RestorationControls(modules)
        self._damage_mask = None
        self._task: _RestorationTask | None = None
        self.restoration_connected = (modules is not None
                                      and modules.restoration == Availability.AVAILABLE)
        self.features_connected = (modules is not None
                                   and modules.features == Availability.AVAILABLE)
        self._features = None
        if self.restoration_connected:
            self.controls.bind_actions(mask_editor=self.edit_mask, restoration=self._start_restoration)
        self.controls.damage.currentIndexChanged.connect(self._prepare_request)
        self.controls.severity.currentIndexChanged.connect(self._prepare_request)
        activity = QHBoxLayout()
        activity.setSpacing(SPACE.md)
        activity.addWidget(label(TEXT["activity"], size=TYPE.caption, bold=True, role="secondary"))
        self.activity_message = label(TEXT["startup"], size=TYPE.caption, role="secondary")
        self.activity_message.setWordWrap(True)
        activity.addWidget(self.activity_message, 1)
        column.addLayout(activity)
        self.viewport_panel.activity.connect(self.activity_message.setText)
        self.viewport_panel.loading_changed.connect(self.inspector.set_busy)
        self.viewport_panel.loading_changed.connect(self.controls.set_busy)
        self.viewport_panel.viewport.view_changed.connect(self._sync_console_source)
        self.viewport_panel.viewport.detail_selected.connect(self.inspector.set_detail_region)
        self.inspector.detail_center_button.clicked.connect(self._select_detail_center)
        self.viewport_panel.load_finished.connect(self._source_loaded)
        self.viewport_panel.focus_requested.connect(self.set_focus_mode)
        self.viewport_panel.export_requested.connect(self.export_pdf)
        self.set_compact(False)

    def hasHeightForWidth(self) -> bool:
        # Wrapped captions make the layout report a preferred height for each
        # width, and the scroll area would size the page to it. On desktop the
        # page fills the visible area instead, so it only scrolls below its minimum.
        return bool(self._compact) and super().hasHeightForWidth()

    @property
    def focus_mode(self) -> bool:
        return self._focus_mode

    def set_focus_mode(self, focused: bool) -> None:
        focused = bool(focused)
        if self._focus_mode == focused:
            return
        self._focus_mode = focused
        # The console stays usable as a slim strip; only the side panels hide.
        self.controls.set_strip(focused)
        self._place_panels()
        self.viewport_panel.set_focus_mode(focused)
        self.activity_message.setText(TEXT["focus_on" if focused else "focus_off"])
        target = (self.viewport_panel.viewport if self.viewport_panel.viewport.image_loaded
                  else self.viewport_panel.load_button)
        target.setFocus(Qt.FocusReason.OtherFocusReason)
        self.focus_mode_changed.emit(focused)

    def _source_loaded(self, success: bool) -> None:
        if success:
            self.inspector.source_note.setText(TEXT["image_loaded_note"])
        else:
            self.inspector.set_load_failed()

    def _sync_console_source(self) -> None:
        viewport = self.viewport_panel.viewport
        if self.controls.source_image is not viewport.original_image:
            self.controls.set_source(viewport.original_image, exclusion_mask=viewport.exclusion_mask)
            self._integration_result = None
            self._damage_mask = None
            self._analysis_cleared()
            self.inspector.set_source_image(viewport.original_image)
            self.inspector.set_detail_region(viewport.detail_region)
            self._prepare_request()
        elif self._integration_result is not None and viewport.restoration_result is not self._integration_result.restoration:
            self._integration_result = None
            self.inspector.reset_analysis()
            self._analysis_cleared()

    def _prepare_request(self) -> None:
        """Build the request for the current source, mask and manual labels."""
        viewport = self.viewport_panel.viewport
        damage, severity = self.controls.damage.currentData(), self.controls.severity.currentData()
        if (not self.restoration_connected or not viewport.image_loaded
                or damage is None or severity is None):
            return
        from src.integration import create_request
        try:
            request = create_request(viewport.original_image, damage, severity,
                                     exclusion_mask=viewport.exclusion_mask,
                                     damage_mask=self._damage_mask)
            self.controls.set_prepared_request(request)
        except (TypeError, ValueError):
            self.controls.set_prepared_request(None)
            return
        if damage in (DamageType.SCRATCH, DamageType.PARTIAL_MISSING) and self._damage_mask is None:
            self.controls.note.setText(TEXT["mask_damage_needed"])

    def edit_mask(self) -> None:
        viewport = self.viewport_panel.viewport
        if not viewport.image_loaded or self._task is not None:
            return
        damage = self.controls.damage.currentData()
        dialog = MaskEditorDialog(viewport.original_image, viewport.exclusion_mask, self._damage_mask,
                                  damage_needed=damage in (DamageType.SCRATCH, DamageType.PARTIAL_MISSING),
                                  parent=self.window())
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        damage_mask = dialog.damage_mask
        viewport.exclusion_mask = _frozen(dialog.exclusion_mask)
        self._damage_mask = None if damage_mask is None else _frozen(damage_mask)
        self.controls.set_source(viewport.original_image, exclusion_mask=viewport.exclusion_mask)
        self._prepare_request()
        self.activity_message.setText(TEXT["mask_saved"])

    def _start_restoration(self, request: RestorationRequest) -> None:
        if self._task is not None or request is None:
            return
        task = _RestorationTask(request, features=self.features_connected)
        task.signals.finished.connect(self._restoration_finished)
        task.signals.failed.connect(self._restoration_failed)
        self._task = task
        self.controls.set_busy(True)
        self.activity_message.setText(TEXT["restoration_running"])
        QThreadPool.globalInstance().start(task)

    def _finish_task(self, request: RestorationRequest) -> bool:
        self._task = None
        self.controls.set_busy(False)
        current = self.viewport_panel.viewport.original_image
        if current is None or request.image.shape != current.shape or not np.array_equal(request.image, current):
            self.activity_message.setText(TEXT["restoration_stale"])
            return False
        return True

    def _restoration_finished(self, request: RestorationRequest, result: IntegrationResult,
                              features: FeatureOutcome | None = None) -> None:
        if not self._finish_task(request):
            return
        try:
            self.set_integration_result(result, request=request, features=features)
        except (TypeError, ValueError):
            self.activity_message.setText(TEXT["restoration_failed"].format(message=TEXT["analysis_failed"]))
            return
        self.activity_message.setText(TEXT["restoration_done"])

    def _restoration_failed(self, request: RestorationRequest, message: str) -> None:
        if self._finish_task(request):
            self.activity_message.setText(TEXT["restoration_failed"].format(message=message))

    @property
    def restoration_running(self) -> bool:
        return self._task is not None

    def export_pdf(self, layout: str) -> None:
        """Save the actual result as a PDF: side by side, or the restored image only."""
        result = self._integration_result
        if result is None:
            return
        documents = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        suggested = str(Path(documents or ".") / ("ridgerevive_comparison.pdf" if layout == report.SIDE_BY_SIDE
                                                   else "ridgerevive_restored.pdf"))
        path, _ = QFileDialog.getSaveFileName(self, TEXT["export_dialog"], suggested, TEXT["export_filter"])
        if not path:
            return
        if not path.lower().endswith(".pdf"):
            path += ".pdf"
        self.write_pdf(path, layout)

    def write_pdf(self, path: str, layout: str) -> bool:
        result = self._integration_result
        if result is None:
            return False
        request = result.restoration.request
        height, width = request.image.shape
        verified = int(np.count_nonzero(~result.restoration.exclusion_mask))
        details = [
            (TEXT["export_damage"], DAMAGE_LABELS[request.damage_type.value]),
            (TEXT["export_severity"], SEVERITY_LABELS[request.severity.value]),
            (TEXT["export_dimensions"], f"{width} × {height} px"),
            (TEXT["export_verified"], f"{verified:,} / {width*height:,} px"),
        ]
        if result.quality is not None:
            for key, quality in (("export_quality_before", result.quality.before),
                                 ("export_quality_after", result.quality.after)):
                score = quality.score
                details.append((TEXT[key], TEXT["export_unscored"] if score is None else f"{score:.1f} / 100"))
        try:
            report.export_pdf(path, request.image, result.restoration.restored, layout=layout,
                              details=details, title=TEXT["export_title"],
                              original_caption=TEXT["export_original"],
                              restored_caption=TEXT["export_restored_caption"])
        except (OSError, ValueError):
            self.activity_message.setText(TEXT["export_failed"])
            return False
        self.activity_message.setText(TEXT["export_saved"].format(path=path))
        return True

    def _select_detail_center(self) -> None:
        viewport = self.viewport_panel.viewport
        viewport.select_detail_at(viewport.view_rect().center())

    @property
    def integration_result(self) -> IntegrationResult | None:
        return self._integration_result

    @property
    def features(self) -> FeatureOutcome | None:
        return self._features

    def set_integration_result(self, result: IntegrationResult | None, *,
                               request: RestorationRequest | None = None,
                               features: FeatureOutcome | None = None) -> None:
        viewport = self.viewport_panel.viewport
        if result is None:
            self._integration_result = None
            viewport.set_restoration_result(None)
            self.inspector.reset_analysis()
            self._analysis_cleared()
            return
        readout = read_analysis(result, source_image=viewport.original_image, request=request)
        viewport.set_restoration_result(result.restoration, request=request)
        # Set after the viewer update: replacing a result clears the old features.
        self._integration_result = result
        self._features = features
        self.inspector.show_analysis(readout)
        self.controls.set_summary(self._summary_text(result))
        self.analysis_changed.emit(result, self._features)

    def _analysis_cleared(self) -> None:
        self.controls.set_summary(TEXT["focus_summary_pending"])
        self._features = None
        self.analysis_changed.emit(None, None)

    @staticmethod
    def _summary_text(result: IntegrationResult) -> str:
        def score(report) -> str:
            return TEXT["focus_unscored"] if report is None or report.score is None else f"{report.score:.1f}"
        quality = result.quality
        return TEXT["focus_summary"].format(before=score(quality and quality.before),
                                            after=score(quality and quality.after),
                                            coverage=f"{result.coverage*100:.1f}%")

    def set_compact(self, compact: bool) -> None:
        self._compact = bool(compact)
        self._place_panels()
        self.viewport_panel.set_compact(compact)
        self.updateGeometry()
        gutter = LAYOUT.compact_page_gutter if compact else LAYOUT.page_gutter
        self.layout().setContentsMargins(gutter, SPACE.md, gutter, SPACE.md)

    def _place_panels(self) -> None:
        """Desktop: viewer | console over the two panels. Narrow: one stacked column.
        Focus view keeps the console as a strip under the viewer."""
        compact, focus = bool(self._compact), self._focus_mode
        if self._placement == (compact, focus):
            return
        self._placement = (compact, focus)
        for layout in (self._main_column, self._right_layout, self._column):
            layout.removeWidget(self.controls)
            layout.removeWidget(self.side_panel)
        in_column = not compact and not focus
        width = LAYOUT.right_column_width
        for widget in (self.controls, self.side_panel):
            if in_column:
                widget.setFixedWidth(width)
            else:
                widget.setMinimumWidth(0)
                widget.setMaximumWidth(16777215)
        if in_column:
            self._right_layout.addWidget(self.controls)
            self._right_layout.addWidget(self.side_panel, 1)
        else:
            self._main_column.addWidget(self.controls)
            if compact:
                self._column.insertWidget(1, self.side_panel)
        self.side_panel.setVisible(not focus)
        self.controls.set_compact(compact, column=in_column)

    def refresh_layout(self) -> None:
        """Drop cached layout sizes after a density change.

        Nested layouts and widget items keep their last minimum height; without this a
        smaller dense inspector would still reserve the old height and the
        page would scroll."""
        layouts = [self.layout()]
        while layouts:
            layout = layouts.pop()
            layout.invalidate()
            for index in range(layout.count()):
                item = layout.itemAt(index)
                if item.layout() is not None:
                    layouts.append(item.layout())
                elif item.widget() is not None:
                    # Widget items cache their size until the widget asks again.
                    item.widget().updateGeometry()
                    if item.widget().layout() is not None:
                        layouts.append(item.widget().layout())
        self.updateGeometry()

    def set_tab_order(self, previous: QWidget) -> None:
        panel = self.viewport_panel
        image_controls = (panel.focus_button, panel.viewport, panel.zoom_out_button,
                          panel.zoom_in_button, panel.actual_size_button, panel.fit_button,
                          panel.compare_button, panel.export_button)
        source_controls = (self.inspector.detail_center_button,)
        console_controls = (*self.controls.damage_buttons.values(), self.controls.severity,
                            self.controls.mask_button, self.controls.restore_button)
        groups = (image_controls, console_controls, source_controls) if self._compact else (
            image_controls, source_controls, console_controls)
        for group in groups:
            for control in group:
                QWidget.setTabOrder(previous, control)
                previous = control
