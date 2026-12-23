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
from src.app.widgets.restoration_console import MODE_AUTOMATIC, MODE_MANUAL, RestorationControls
from src.app.widgets.viewport import ViewportPanel
from src.app.analysis_readout import label_source_text, read_analysis
from src.common.contracts import DamageType, RestorationRequest, Severity
from src.integration.classification import (
    REASON_INFERENCE_FAILED, REASON_MODEL_INVALID, REASON_READY, ClassificationOutcome,
    DamageClassifierService, describe_restoration, localization_status, request_from_prediction,
)
from src.integration.models import (
    Availability, ClassificationSource, IntegrationError, IntegrationResult, StageStatus,
)

# Chosen on validation subjects: flagging labels below 0.5 caught 198 of 202 errors,
# and labels at or above it were right 99% of the time.
LOW_CONFIDENCE = 0.5
# A scratch or missing label whose localizer finds less than 50 pixels per
# 96 x 103 image (about 0.5 % of the image) is usually wrong. Chosen on
# validation subjects: it flagged 32 of the 34 wrong scratch/missing labels and
# 11 of the 241 right ones; on test subjects 68 of 72 wrong and 15 right ones.
# The threshold scales with the image area, so a larger scan of the same print
# is judged the same way.
TINY_LOCALIZATION_PIXELS = 50
TINY_LOCALIZATION_REFERENCE_AREA = 96 * 103


def _tiny_localization(prediction) -> bool:
    """True when the AI names scratch/missing damage but localizes almost none of it."""
    mask = getattr(prediction, "damage_mask", None)
    if prediction.damage_type not in (DamageType.SCRATCH, DamageType.PARTIAL_MISSING) or mask is None:
        return False
    # Integer form of: pixels / area < 50 / (96 * 103).
    return int(mask.sum()) * TINY_LOCALIZATION_REFERENCE_AREA < TINY_LOCALIZATION_PIXELS * mask.size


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


class _ClassificationSignals(QObject):
    finished = Signal(int, object)


class _ClassificationTask(QRunnable):
    """Run AI damage detection off the GUI thread for one source generation."""

    def __init__(self, generation: int, image: np.ndarray, service: DamageClassifierService):
        super().__init__()
        self.setAutoDelete(False)
        self.generation = generation
        self.image = image
        self.service = service
        self.signals = _ClassificationSignals()

    def run(self) -> None:
        try:
            outcome = self.service.classify(self.image)
        except Exception as error:  # Never fabricate a prediction; report the failure type only.
            outcome = ClassificationOutcome(StageStatus(
                Availability.FAILED, f"Automatic damage detection failed ({type(error).__name__})."),
                REASON_INFERENCE_FAILED, detail=type(error).__name__)
        self.signals.finished.emit(self.generation, outcome)


class _RestorationTask(QRunnable):
    """Run the shared integration pipeline off the GUI thread."""

    def __init__(self, request: RestorationRequest, *, features: bool = False,
                 source: ClassificationSource = ClassificationSource.MANUAL,
                 prediction=None, matching: bool = False, generation: int = 0):
        super().__init__()
        self.setAutoDelete(False)
        self.request = request
        self.features = features
        self.source = source
        self.prediction = prediction
        self.matching = matching
        self.generation = generation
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
            options = dict(classification_source=self.source, prediction=self.prediction,
                           matching=self.matching)
            try:
                result = pipeline.run(self.request, heatmaps=HeatmapOptions(), **options)
            except IntegrationError as error:
                if error.stage != "heatmap":
                    raise
                # Heatmaps are optional; keep the restoration and quality result.
                result = pipeline.run(self.request, **options)
        except IntegrationError as error:
            self.signals.failed.emit(self.request, error.status.message or str(error))
        except Exception as error:  # Dependency text can hold paths; show the type only.
            self.signals.failed.emit(self.request, type(error).__name__)
        else:
            self.signals.finished.emit(self.request, result, self._extract(result))


class CommandCenter(QWidget):
    focus_mode_changed = Signal(bool)
    analysis_changed = Signal(object, object)
    results_requested = Signal()

    def __init__(self, clock: MotionClock | None = None,
                 geometry: FingerprintGeometry | None = None,
                 modules: ModuleAvailability | None = None,
                 classifier: DamageClassifierService | None = None):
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
        self.controls.results_requested.connect(self.results_requested)
        self._damage_mask = None
        self._task: _RestorationTask | None = None
        self.restoration_connected = (modules is not None
                                      and modules.restoration == Availability.AVAILABLE)
        self.features_connected = (modules is not None
                                   and modules.features == Availability.AVAILABLE)
        # The pipeline reports matching readiness only when a matcher is really wired up.
        self.matching_connected = (self.features_connected and modules is not None
                                   and modules.matching == Availability.AVAILABLE)
        self._features = None
        # Automatic classification: one service per window, so the model loads once.
        if classifier is None and modules is not None and modules.classification == Availability.AVAILABLE:
            classifier = DamageClassifierService()
        self.classifier = classifier
        self._generation = 0
        self._classification: ClassificationOutcome | None = None
        self._classification_tasks: dict[int, _ClassificationTask] = {}
        self._applying_prediction = False
        self._prepared: tuple | None = None  # (request, source, prediction)
        self._busy_flags: set[str] = set()
        if self.restoration_connected:
            self.controls.bind_actions(mask_editor=self.edit_mask, restoration=self._start_restoration)
        self.controls.damage.currentIndexChanged.connect(self._prepare_request)
        self.controls.severity.currentIndexChanged.connect(self._prepare_request)
        self.controls.engine_changed.connect(self._engine_changed)
        self.controls.mode_changed.connect(self._mode_changed)
        self._initial_mode()
        activity = QHBoxLayout()
        activity.setSpacing(SPACE.md)
        activity.addWidget(label(TEXT["activity"], size=TYPE.caption, bold=True, role="secondary"))
        self.activity_message = label(TEXT["startup"], size=TYPE.caption, role="secondary")
        self.activity_message.setWordWrap(True)
        activity.addWidget(self.activity_message, 1)
        column.addLayout(activity)
        self.viewport_panel.activity.connect(self.activity_message.setText)
        self.viewport_panel.loading_changed.connect(self.inspector.set_busy)
        self.viewport_panel.loading_changed.connect(lambda busy: self._set_busy("loading", busy))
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
            # A new image: nothing from the previous one may carry over. A known
            # missing or broken model stays reported, without any prediction.
            self._generation += 1
            self._classification = self._unavailable_classifier()
            self._prepared = None
            self.controls.set_source(viewport.original_image, exclusion_mask=viewport.exclusion_mask)
            self._integration_result = None
            self._damage_mask = None
            self._analysis_cleared()
            self.inspector.set_source_image(viewport.original_image)
            self.inspector.set_detail_region(viewport.detail_region)
            self._prepare_request()
            if self.controls.mode == MODE_AUTOMATIC:
                self.start_classification()
        elif self._integration_result is not None and viewport.restoration_result is not self._integration_result.restoration:
            self._integration_result = None
            self.inspector.reset_analysis()
            self._analysis_cleared()

    # Automatic classification ---------------------------------------------------
    @property
    def classification(self) -> ClassificationOutcome | None:
        return self._classification

    @property
    def prediction(self):
        """The current image's real AI prediction, or None."""
        outcome = self._classification
        return outcome.prediction if outcome is not None and outcome.available else None

    @property
    def classification_running(self) -> bool:
        """True while the current image is being classified."""
        return self._generation in self._classification_tasks

    @property
    def prediction_overridden(self) -> bool:
        """True when the user changed the AI labels or painted their own damage mask."""
        prediction = self.prediction
        if prediction is None or self.controls.mode != MODE_AUTOMATIC:
            return False
        return (self.controls.damage.currentData() != prediction.damage_type
                or self.controls.severity.currentData() != prediction.severity
                or self._damage_mask is not None)

    def _unavailable_classifier(self) -> ClassificationOutcome | None:
        """The cheap preflight outcome when the classifier cannot run, else None."""
        if self.classifier is None:
            return None
        check = self.classifier.preflight()
        return None if check.reason == REASON_READY else check

    def _initial_mode(self) -> None:
        service = self.classifier
        self.controls.set_automatic_enabled(service is not None)
        if service is None:
            self._refresh_detection()
            return
        check = service.preflight()
        ready = check.reason == REASON_READY
        self.controls.model_status.setText(TEXT["model_ready" if ready else "model_missing_short"])
        self.controls.model_status.setToolTip(check.status.message or TEXT["model_ready"])
        if ready:
            self.controls.set_mode(MODE_AUTOMATIC, notify=False)
        else:
            # Keep Manual Selection usable and say why automatic detection is off.
            self._classification = check
        self._refresh_detection()

    def _mode_changed(self, mode: str) -> None:
        if mode == MODE_AUTOMATIC:
            if self.prediction is not None:
                # Returning to Automatic Detection restores the AI result.
                self._damage_mask = None
                self._apply_prediction()
                return
            if self.viewport_panel.viewport.image_loaded and self.start_classification():
                return
        self._prepare_request()

    def start_classification(self) -> bool:
        """Classify the current image in a worker; the result is tied to this image only."""
        viewport = self.viewport_panel.viewport
        service = self.classifier
        if service is None or not viewport.image_loaded or self.classification_running:
            return False
        check = service.preflight()
        if check.reason != REASON_READY:
            self._classification = check
            self._report_classification_unavailable(check)
            self._prepare_request()
            return False
        task = _ClassificationTask(self._generation, viewport.original_image, service)
        task.signals.finished.connect(self._classification_finished)
        self._classification_tasks[task.generation] = task
        self._classification = None
        self._set_busy("classifying", True)
        self.activity_message.setText(TEXT["classification_running_activity"])
        self._refresh_detection()
        QThreadPool.globalInstance().start(task)
        return True

    def _classification_finished(self, generation: int, outcome: ClassificationOutcome) -> None:
        self._classification_tasks.pop(generation, None)
        if not self._classification_tasks:
            self._set_busy("classifying", False)
        if generation != self._generation:
            # Belongs to a previous image; never carry it over. Make sure the
            # current image gets its own classification.
            if (self.controls.mode == MODE_AUTOMATIC and self._classification is None
                    and not self.classification_running):
                self.start_classification()
            return
        self._classification = outcome
        if not outcome.available:
            if outcome.reason == REASON_MODEL_INVALID:
                self.controls.model_status.setText(TEXT["model_failed_short"])
                self.controls.model_status.setToolTip(outcome.status.message or "")
            self._report_classification_unavailable(outcome)
            self._prepare_request()
            return
        prediction = outcome.prediction
        self.activity_message.setText(TEXT["classification_done_activity"].format(
            damage=DAMAGE_LABELS[prediction.damage_type.value],
            severity=SEVERITY_LABELS[prediction.severity.value],
            confidence=f"{prediction.confidence:.0%}"))
        if self.controls.mode == MODE_AUTOMATIC:
            self._apply_prediction()
        else:
            self._refresh_detection()

    def _report_classification_unavailable(self, outcome: ClassificationOutcome) -> None:
        if self.controls.mode == MODE_AUTOMATIC:
            self.activity_message.setText(TEXT["classification_unavailable_activity"].format(
                message=outcome.status.message or ""))
        self._refresh_detection()

    def _apply_prediction(self) -> None:
        """Show the AI labels in the controls, then prepare the automatic request."""
        prediction = self.prediction
        if prediction is None:
            return
        self._applying_prediction = True
        try:
            self.controls.damage.setCurrentIndex(self.controls.damage.findData(prediction.damage_type))
            self.controls.severity.setCurrentIndex(self.controls.severity.findData(prediction.severity))
        finally:
            self._applying_prediction = False
        self._prepare_request()

    def _set_busy(self, flag: str, busy: bool) -> None:
        if busy:
            self._busy_flags.add(flag)
        else:
            self._busy_flags.discard(flag)
        self.controls.set_busy(bool(self._busy_flags))

    # Request preparation --------------------------------------------------------
    @property
    def prepared_source(self) -> ClassificationSource | None:
        return None if self._prepared is None else self._prepared[1]

    def _prepare_request(self) -> None:
        """Build the request for the current source, mask and AI or manual labels."""
        if self._applying_prediction:
            return
        self._prepared = None
        viewport = self.viewport_panel.viewport
        damage, severity = self.controls.damage.currentData(), self.controls.severity.currentData()
        if (not self.restoration_connected or not viewport.image_loaded
                or damage is None or severity is None):
            self._refresh_detection()
            return
        automatic = self.controls.mode == MODE_AUTOMATIC
        prediction = self.prediction if automatic else None
        if automatic and prediction is None:
            # No real prediction: never fall back to placeholder labels.
            self.controls.set_prepared_request(None)
            self._refresh_detection()
            return
        from src.integration import create_request
        try:
            if prediction is not None and not self.prediction_overridden:
                request = request_from_prediction(viewport.original_image, prediction,
                                                  verification_exclusion=viewport.exclusion_mask)
                source = ClassificationSource.AUTOMATIC
            else:
                request = create_request(viewport.original_image, damage, severity,
                                         exclusion_mask=viewport.exclusion_mask,
                                         damage_mask=self._damage_mask)
                source = ClassificationSource.MANUAL
            self.controls.set_prepared_request(request)
        except (TypeError, ValueError):
            self.controls.set_prepared_request(None)
            self._refresh_detection()
            return
        self._prepared = (request, source, prediction)
        if damage in (DamageType.SCRATCH, DamageType.PARTIAL_MISSING) and request.damage_mask is None:
            self.controls.note.setText(TEXT["mask_damage_needed"])
        elif damage in (DamageType.NOISE, DamageType.LOW_CONTRAST) and request.damage_mask is None:
            self.controls.note.setText(TEXT["mask_damage_recommended"])
        self._refresh_detection()

    def _engine_changed(self, _engine: str) -> None:
        """A new engine applies to the next restoration; show the method it will use."""
        self._prepare_request()
        self._refresh_detection()

    @staticmethod
    def _method_text(damage: DamageType, severity: Severity, request=None) -> str:
        """Ask the restoration module which policy it would run for these labels."""
        probe = request or RestorationRequest(np.zeros((1, 1), np.uint8), damage, severity, None, np.ones((1, 1), bool))
        try:
            from src.restoration.adaptive_restorer import learned_model_name
            if learned_model_name(probe) is not None:
                return TEXT["method_with_severity"].format(method=TEXT["method_learned"],
                                                           severity=SEVERITY_LABELS[severity.value])
        except Exception:
            pass
        try:
            plan = describe_restoration(probe)
        except Exception:
            return "—"
        if plan.method == "flat_gap":
            return TEXT["method_flat_gap"]
        if not plan.edits_pixels:
            return TEXT["method_none_clean" if damage == DamageType.CLEAN else "method_none_exclude"]
        if damage == DamageType.BLUR and severity == Severity.SEVERE:
            return TEXT["method_blur_severe"]
        method = TEXT.get("method_" + plan.method, plan.method.replace("_", " ").capitalize())
        return TEXT["method_with_severity"].format(method=method, severity=SEVERITY_LABELS[severity.value])

    @staticmethod
    def _localization_text(damage: DamageType, damage_mask) -> str:
        status = localization_status(damage, damage_mask)
        if status.state == Availability.AVAILABLE:
            return TEXT["localization_available"].format(pixels=f"{int(np.count_nonzero(damage_mask)):,}")
        if status.state == Availability.NOT_REQUESTED:
            return TEXT["localization_not_needed"]
        return TEXT["localization_blocks" if damage in (DamageType.SCRATCH, DamageType.PARTIAL_MISSING)
                    else "localization_unavailable"]

    def _refresh_detection(self) -> None:
        """Show the AI or manual labels actually used; never invent a prediction."""
        controls = self.controls
        prediction = None if self.classification_running else self.prediction
        controls.set_probabilities(getattr(prediction, "probabilities", None))
        damage, severity = controls.damage.currentData(), controls.severity.currentData()
        loaded = self.viewport_panel.viewport.image_loaded
        values = {}
        if damage is not None and severity is not None:
            values["method"] = self._method_text(damage, severity, self._prepared[0] if self._prepared else None)
        if damage is None or severity is None:
            controls.set_detection({}, "")
            return
        if controls.mode == MODE_MANUAL:
            values.update(damage=DAMAGE_LABELS[damage.value], severity=SEVERITY_LABELS[severity.value],
                          confidence=TEXT["detection_manual_value"],
                          localization=self._localization_text(damage, self._damage_mask))
            # The checked mode button already says Manual Selection; only a
            # missing or broken AI model needs a visible explanation here.
            outcome = self._classification
            warning = (outcome.status.message if outcome is not None and not outcome.available
                       and outcome.status.message else "")
            controls.set_detection(values, warning, warning=bool(warning))
            return
        prediction = self.prediction
        if self.classification_running:
            controls.set_detection({}, TEXT["detection_running"])
        elif prediction is None:
            outcome = self._classification
            if outcome is not None and outcome.status.message and not outcome.available:
                controls.set_detection({}, f"{outcome.status.message} {TEXT['detection_switch_manual']}",
                                       warning=True)
            else:
                controls.set_detection({}, TEXT["detection_waiting" if not loaded else "detection_running"])
        elif self.prediction_overridden:
            values.update(damage=DAMAGE_LABELS[damage.value], severity=SEVERITY_LABELS[severity.value],
                          confidence=f"{prediction.confidence:.0%} (AI)",
                          localization=self._localization_text(damage, self._damage_mask))
            controls.set_detection(values, TEXT["detection_overridden"].format(
                damage=DAMAGE_LABELS[prediction.damage_type.value],
                severity=SEVERITY_LABELS[prediction.severity.value]), changed=True)
        else:
            values.update(damage=DAMAGE_LABELS[prediction.damage_type.value],
                          severity=SEVERITY_LABELS[prediction.severity.value],
                          confidence=f"{prediction.confidence:.0%}",
                          localization=self._localization_text(prediction.damage_type, prediction.damage_mask))
            if getattr(prediction, "needs_review", False):
                controls.set_detection(values, TEXT["detection_needs_review"], warning=True)
            elif _tiny_localization(prediction):
                controls.set_detection(values, TEXT["detection_tiny_localization"].format(
                    damage=DAMAGE_LABELS[prediction.damage_type.value],
                    damage_lower=DAMAGE_LABELS[prediction.damage_type.value].lower(),
                    pixels=int(prediction.damage_mask.sum()),
                    share=f"{prediction.damage_mask.mean():.1%}"), warning=True)
            elif prediction.confidence < LOW_CONFIDENCE:
                controls.set_detection(values, TEXT["detection_low_confidence"].format(
                    confidence=prediction.confidence), warning=True)
            else:
                controls.set_detection(values, TEXT["detection_ai"])

    def edit_mask(self) -> None:
        viewport = self.viewport_panel.viewport
        if not viewport.image_loaded or self._task is not None:
            return
        damage = self.controls.damage.currentData()
        prediction = self.prediction if self.controls.mode == MODE_AUTOMATIC else None
        shown = self._damage_mask
        if shown is None and prediction is not None and not self.prediction_overridden:
            shown = prediction.damage_mask
        dialog = MaskEditorDialog(viewport.original_image, viewport.exclusion_mask, shown,
                                  source_path=getattr(viewport, "source_path", None),
                                  damage_needed=damage in (DamageType.SCRATCH, DamageType.PARTIAL_MISSING),
                                  parent=self.window())
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if dialog.dataset_blur and dialog.damage_mask is not None:
            self.controls.set_mode(MODE_MANUAL)
            self.controls.damage.setCurrentIndex(self.controls.damage.findData(DamageType.BLUR))
            level = Severity(dialog.dataset_blur)
            self.controls.severity.setCurrentIndex(self.controls.severity.findData(level))
        self.apply_masks(dialog.exclusion_mask, dialog.damage_mask)

    def apply_masks(self, exclusion_mask: np.ndarray, damage_mask: np.ndarray | None) -> None:
        """Store the user's verification (and optional damage) mask for the current image.

        In Automatic Detection an unchanged AI damage mask stays an AI result;
        a different one is a user change and is reported as such. An empty
        damage mask counts as none painted.
        """
        viewport = self.viewport_panel.viewport
        for mask in (exclusion_mask, damage_mask):
            if mask is not None and (not isinstance(mask, np.ndarray) or mask.dtype != np.bool_
                                     or mask.shape != viewport.original_image.shape):
                raise ValueError("Masks must be boolean arrays aligned with the current image")
        if damage_mask is not None and not damage_mask.any():
            # The editor always returns a damage layer; an unpainted one means
            # "no damage painted", never "erase the AI's localized damage".
            damage_mask = None
        prediction = self.prediction if self.controls.mode == MODE_AUTOMATIC else None
        if prediction is not None and damage_mask is not None and prediction.damage_mask is not None \
                and np.array_equal(damage_mask, prediction.damage_mask):
            damage_mask = None
        viewport.exclusion_mask = _frozen(exclusion_mask)
        self._damage_mask = None if damage_mask is None else _frozen(damage_mask)
        self.controls.set_source(viewport.original_image, exclusion_mask=viewport.exclusion_mask)
        self._prepare_request()
        self.activity_message.setText(TEXT["mask_saved"])

    def _start_restoration(self, request: RestorationRequest) -> None:
        if self._task is not None or request is None:
            return
        prepared = self._prepared
        if prepared is None or prepared[0] is not request:
            return  # Only the request prepared for the current image and labels may run.
        _, source, prediction = prepared
        task = _RestorationTask(request, features=self.features_connected, source=source,
                                prediction=prediction, matching=self.matching_connected,
                                generation=self._generation)
        task.signals.finished.connect(self._restoration_finished)
        task.signals.failed.connect(self._restoration_failed)
        self._task = task
        self._set_busy("restoring", True)
        self.activity_message.setText(TEXT["restoration_running"])
        QThreadPool.globalInstance().start(task)

    def _finish_task(self, request: RestorationRequest) -> bool:
        task, self._task = self._task, None
        self._set_busy("restoring", False)
        current = self.viewport_panel.viewport.original_image
        if task is not None and task.generation != self._generation:
            self.activity_message.setText(TEXT["restoration_stale"])
            return False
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
            (TEXT["export_label_source"], label_source_text(result)),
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
        self.controls.set_result_ready(True)
        self.analysis_changed.emit(result, self._features)

    def _analysis_cleared(self) -> None:
        self.controls.set_summary(TEXT["focus_summary_pending"])
        self.controls.set_result_ready(False)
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
