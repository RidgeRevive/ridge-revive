"""Matching page: the original and the restored print against one reference.

The page computes no score itself. Both match results come from
src.matching.compare_matching, run off the GUI thread, with either the
classical matcher or the fitted logistic model (models/logistic.json, loaded
with MLMatcher.load and decided with MLMatcher.accepts). Any change to the
restoration, the reference or the algorithm retires earlier results instead
of showing them as current. Masking is unchanged: compare_matching applies the
probe's matching mask and the reference's own verified area for both matchers.

View Minutiae draws the finished comparison with src.matching.minutiae_view
.render_minutiae, off the GUI thread, from exactly the inputs and matcher that
produced the shown scores. The drawing is display only and never fed back.
"""
from dataclasses import dataclass
from math import degrees
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, QStandardPaths, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup, QDialog, QDialogButtonBox, QFileDialog, QGridLayout, QHBoxLayout, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

from src.app.text import TEXT
from src.app.theme import COLORS, SPACE, TYPE, color, font
from src.app.widgets.mask_editor import MaskEditorDialog
from src.app.widgets.primitives import Card, SelectionCombo, action, label

PAIR_INK, POINT_INK = "#13866A", "#0FA3C2"
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
CLASSICAL, ML = "classical", "ml"
# Local weights, kept out of version control (see src/matching/README.md).
MODEL_PATH = Path(__file__).resolve().parents[3]/"models"/"logistic.json"


def load_ml_model(path: Path):
    """Return (model, None) or (None, reason); a missing or invalid file never raises."""
    from src.matching import MLMatcher
    if not path.is_file():
        return None, "missing"
    try:
        return MLMatcher.load(path), None
    except Exception as error:  # Paths stay out of the message.
        return None, type(error).__name__


# A Match resting on fewer matched minutia pairs is flagged as weak evidence.
# On the validation subjects no impostor ever reached more than 4 pairs.
WEAK_EVIDENCE_PAIRS = 5


def ml_decision(model, result) -> str:
    """Text key for model.accepts(): match, no match, insufficient data or score only."""
    if model is None:
        return ""
    try:
        decision = model.accepts(result)
    except ValueError:
        return "matching_decision_no_threshold"
    if decision is None:
        return "matching_decision_insufficient"
    return "matching_decision_match" if decision else "matching_decision_no_match"


def _gray_image(gray: np.ndarray) -> QImage:
    gray = np.ascontiguousarray(gray, np.uint8)
    height, width = gray.shape
    return QImage(gray.data, width, height, width, QImage.Format.Format_Grayscale8).copy()


class PairView(QWidget):
    """Probe and reference side by side, with a line for every matched pair."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._probe = QImage()
        self._reference = QImage()
        self._probe_points = np.zeros((0, 2))
        self._reference_points = np.zeros((0, 2))
        self._pairs: tuple = ()
        self.captions = ("", "")
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_images(self, probe, reference, probe_points=(), reference_points=(), pairs=(),
                   captions=("", "")) -> None:
        self._probe = QImage() if probe is None else _gray_image(probe)
        self._reference = QImage() if reference is None else _gray_image(reference)
        self._probe_points = np.array(probe_points, float).reshape(-1, 2)
        self._reference_points = np.array(reference_points, float).reshape(-1, 2)
        self._pairs = tuple(pairs)
        self.captions = captions
        self.update()

    @property
    def pair_count(self) -> int:
        return len(self._pairs)

    def _frames(self):
        gap = SPACE.lg
        area = QRectF(0, 30, self.width(), self.height()-30)
        half = (area.width()-gap)/2
        return (QRectF(area.left(), area.top(), half, area.height()),
                QRectF(area.left()+half+gap, area.top(), half, area.height()))

    @staticmethod
    def _fit(image: QImage, frame: QRectF):
        if image.isNull():
            return None, 0.0
        scale = min(frame.width()/image.width(), frame.height()/image.height())
        width, height = image.width()*scale, image.height()*scale
        return QRectF(frame.center().x()-width/2, frame.center().y()-height/2, width, height), scale

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        frames = self._frames()
        targets = []
        for frame, image, caption in zip(frames, (self._probe, self._reference), self.captions):
            painter.setFont(font(TYPE.body, bold=True))
            painter.setPen(color(COLORS.text))
            painter.drawText(QRectF(frame.left(), 0, frame.width(), 24),
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, caption)
            painter.setBrush(color(COLORS.canvas))
            painter.setPen(QPen(color(COLORS.surface_border), 1))
            painter.drawRoundedRect(frame.adjusted(.5, .5, -.5, -.5), 12, 12)
            target, scale = self._fit(image, frame)
            targets.append((target, scale))
            if target is not None:
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, scale < 1)
                painter.drawImage(target, image)

        def screen(points, index):
            target, scale = targets[index]
            return [QPointF(target.left()+(x+.5)*scale, target.top()+(y+.5)*scale) for x, y in points]

        if any(target is None for target, _ in targets):
            return
        probe_xy = screen(self._probe_points, 0)
        reference_xy = screen(self._reference_points, 1)
        faint = QColor(POINT_INK)
        faint.setAlpha(110)
        painter.setPen(QPen(faint, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for point in probe_xy + reference_xy:
            painter.drawEllipse(point, 1.6, 1.6)
        line = QColor(PAIR_INK)
        line.setAlpha(170)
        painter.setPen(QPen(line, 1.4))
        for a, b in self._pairs:
            painter.drawLine(probe_xy[a], reference_xy[b])
        painter.setPen(QPen(QColor(PAIR_INK), 1.6))
        for a, b in self._pairs:
            painter.drawEllipse(probe_xy[a], 3.5, 3.5)
            painter.drawEllipse(reference_xy[b], 3.5, 3.5)


def reference_result(image: np.ndarray, exclusion_mask: np.ndarray):
    """Wrap a reference capture as an unrestored, independent RestorationResult.

    compare_matching reads the original side of the reference with its own
    eligibility, so the reference is never filtered or filled.
    """
    from src.common.contracts import DamageType, RestorationRequest, RestorationResult, Severity
    request = RestorationRequest(image, DamageType.CLEAN, Severity.NONE, None, exclusion_mask)
    return RestorationResult(request, request.image, np.zeros(request.image.shape, bool))


@dataclass(frozen=True, eq=False)
class MatchOutcome:
    """A finished MatchingComparison for one (restoration, reference) generation."""

    comparison: object
    algorithm: str = CLASSICAL
    model: object = None  # The MLMatcher that produced the scores, if any.
    # The exact inputs of this comparison, so a drawing can never mix generations.
    probe: object = None
    reference: object = None


class _MatchSignals(QObject):
    finished = Signal(int, object)
    failed = Signal(int, str)


class _MatchTask(QRunnable):
    def __init__(self, generation: int, restoration, image, exclusion_mask, algorithm=CLASSICAL, model=None):
        super().__init__()
        self.algorithm = algorithm
        self.model = model
        self.generation = generation
        self.restoration = restoration
        self.image = image
        self.exclusion_mask = exclusion_mask
        self.signals = _MatchSignals()

    def run(self) -> None:
        try:
            from src.matching import compare_matching
            reference = reference_result(self.image, self.exclusion_mask)
            # matcher=None keeps the classical baseline.
            comparison = compare_matching(self.restoration, reference, matcher=self.model)
        except Exception as error:  # Dependency text can hold paths; show the type only.
            self.signals.failed.emit(self.generation, type(error).__name__)
        else:
            self.signals.finished.emit(self.generation, MatchOutcome(
                comparison, self.algorithm, self.model, self.restoration, reference))


class _MinutiaeTask(QRunnable):
    """Draw one finished comparison with Person 4's render_minutiae."""

    def __init__(self, generation: int, outcome: MatchOutcome):
        super().__init__()
        self.generation = generation
        self.outcome = outcome
        self.signals = _MatchSignals()

    def run(self) -> None:
        try:
            from src.matching.minutiae_view import render_minutiae
            rgb = render_minutiae(self.outcome.probe, self.outcome.reference, self.outcome.model)
            rgb = np.asarray(rgb)
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
                raise TypeError("render_minutiae must return an RGB uint8 image")
        except Exception as error:  # Show the type only.
            self.signals.failed.emit(self.generation, type(error).__name__)
        else:
            self.signals.finished.emit(self.generation, np.ascontiguousarray(rgb))


def _rgb_image(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb, np.uint8)
    height, width, _ = rgb.shape
    return QImage(rgb.data, width, height, 3*width, QImage.Format.Format_RGB888).copy()


class _FitImage(QWidget):
    """An RGB image scaled to fit, without stretching."""

    def __init__(self, rgb: np.ndarray, parent=None):
        super().__init__(parent)
        self.image = _rgb_image(rgb)
        self.setMinimumSize(360, 340)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def paintEvent(self, event):
        painter = QPainter(self)
        area = QRectF(self.rect())
        scale = min(area.width()/self.image.width(), area.height()/self.image.height())
        width, height = self.image.width()*scale, self.image.height()*scale
        target = QRectF(area.center().x()-width/2, area.center().y()-height/2, width, height)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawImage(target, self.image)


class MinutiaeDialog(QDialog):
    """Read-only minutiae drawing for the current comparison, with PNG export."""

    def __init__(self, rgb: np.ndarray, algorithm: str, parent=None):
        super().__init__(parent)
        self.rgb = rgb
        name = TEXT["matching_algorithm_ml" if algorithm == ML else "matching_algorithm_classical"]
        self.setWindowTitle(TEXT["matching_minutiae_title"].format(algorithm=name))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(SPACE.lg, SPACE.lg, SPACE.lg, SPACE.lg)
        layout.setSpacing(SPACE.sm)
        self.view = _FitImage(rgb)
        layout.addWidget(self.view, 1)
        note = label(TEXT["matching_minutiae_note"], size=TYPE.caption, role="secondary")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.save_status = label("", size=TYPE.caption, role="secondary")
        self.save_status.hide()
        layout.addWidget(self.save_status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.save_button = buttons.addButton(TEXT["matching_minutiae_save"],
                                             QDialogButtonBox.ButtonRole.ActionRole)
        self.save_button.clicked.connect(self.choose_save_path)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(760, 780)

    def choose_save_path(self) -> None:
        folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.PicturesLocation)
        path, _ = QFileDialog.getSaveFileName(self, TEXT["matching_minutiae_save"].rstrip("…"),
                                              str(Path(folder)/"minutiae.png"), "PNG image (*.png)")
        if path:
            self.save(path)

    def save(self, path: str) -> bool:
        ok = _rgb_image(self.rgb).save(path, "PNG")
        self.save_status.setText(TEXT["matching_minutiae_saved" if ok else "matching_minutiae_save_failed"])
        self.save_status.show()
        return ok


# Metric key, label key, format.
ROWS = (
    ("detected", "matching_metric_detected"),
    ("matched", "matching_metric_matched"),
    ("score", "matching_metric_score"),
    ("rotation", "matching_metric_rotation"),
    ("shift", "matching_metric_shift"),
    ("decision", "matching_metric_decision"),
)


class MatchingPage(QWidget):
    workspace_requested = Signal()
    match_finished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._result = None
        self._features = None
        self._reference_image: np.ndarray | None = None
        self._reference_exclusion: np.ndarray | None = None
        self._outcome: MatchOutcome | None = None
        self._generation = 0
        self._task: _MatchTask | None = None
        # Retired tasks stay referenced until they report, so their signals live on.
        self._inflight: dict[int, _MatchTask] = {}
        self._side = "after"
        self._minutiae_task: _MinutiaeTask | None = None
        self._minutiae_inflight: dict[int, _MinutiaeTask] = {}
        self.minutiae_dialog: MinutiaeDialog | None = None
        self.show_dialogs = True  # Tests turn this off; the drawing is kept either way.
        self.minutiae_image: np.ndarray | None = None
        self.model_path = MODEL_PATH
        self._model_warning = ""

        column = QHBoxLayout(self)
        column.setContentsMargins(24, SPACE.sm, 24, SPACE.sm)
        column.setSpacing(SPACE.lg)

        self.reference_card = Card()
        self.reference_card.setFixedWidth(430)
        side = QVBoxLayout(self.reference_card)
        side.setContentsMargins(SPACE.panel, SPACE.lg, SPACE.panel, SPACE.lg)
        side.setSpacing(SPACE.sm)
        side.addWidget(label(TEXT["matching_reference_title"], size=TYPE.subheading, bold=True))
        help_text = label(TEXT["matching_reference_help"], size=TYPE.caption, role="secondary")
        help_text.setWordWrap(True)
        side.addWidget(help_text)
        self.reference_preview = PreviewView()
        side.addWidget(self.reference_preview, 1)
        self.reference_status = label(TEXT["matching_no_reference"], size=TYPE.caption, role="secondary")
        self.reference_status.setWordWrap(True)
        side.addWidget(self.reference_status)
        buttons = QHBoxLayout()
        buttons.setSpacing(SPACE.sm)
        self.open_button = action(TEXT["matching_open_reference"])
        self.open_button.clicked.connect(self.choose_reference)
        self.verify_button = action(TEXT["matching_verify_reference"], enabled=False)
        self.verify_button.clicked.connect(self.edit_reference_mask)
        buttons.addWidget(self.open_button)
        buttons.addWidget(self.verify_button)
        side.addLayout(buttons)
        side.addWidget(label(TEXT["matching_algorithm"], size=TYPE.caption, bold=True, role="secondary"))
        self.algorithm_combo = SelectionCombo()
        self.algorithm_combo.addItem(TEXT["matching_algorithm_classical"], CLASSICAL)
        self.algorithm_combo.addItem(TEXT["matching_algorithm_ml"], ML)
        self.algorithm_combo.currentIndexChanged.connect(self._algorithm_changed)
        side.addWidget(self.algorithm_combo)
        self.model_status = label("", size=TYPE.caption, role="secondary")
        self.model_status.setWordWrap(True)
        self.model_status.hide()
        side.addWidget(self.model_status)
        self.run_button = action(TEXT["matching_run"], primary=True, enabled=False)
        self.run_button.clicked.connect(self.start_match)
        side.addWidget(self.run_button)
        back = action(TEXT["quality_back"])
        back.clicked.connect(self.workspace_requested)
        side.addWidget(back)
        column.addWidget(self.reference_card)

        self.results_card = Card()
        results = QVBoxLayout(self.results_card)
        results.setContentsMargins(SPACE.panel, SPACE.lg, SPACE.panel, SPACE.lg)
        results.setSpacing(SPACE.sm)
        heading = QHBoxLayout()
        heading.addWidget(label(TEXT["matching_results_title"], size=TYPE.subheading, bold=True))
        heading.addStretch()
        self.side_group = QButtonGroup(self)
        self.side_buttons = {}
        for key, text_key in (("before", "matching_show_before"), ("after", "matching_show_after")):
            button = QPushButton(TEXT[text_key])
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setStyleSheet(
                f"QPushButton {{ border: 1px solid {COLORS.surface_border}; border-radius: 8px; padding: 6px 16px;"
                f" background: transparent; font-weight: 600; }}"
                f"QPushButton:checked {{ background: {COLORS.blue}; color: {COLORS.on_primary}; border-color: {COLORS.blue}; }}")
            self.side_group.addButton(button)
            self.side_buttons[key] = button
            heading.addWidget(button)
        self.side_buttons["after"].setChecked(True)
        self.side_buttons["before"].clicked.connect(lambda: self._show_side("before"))
        self.side_buttons["after"].clicked.connect(lambda: self._show_side("after"))
        self.minutiae_button = action(TEXT["matching_view_minutiae"], enabled=False)
        self.minutiae_button.setToolTip(TEXT["matching_minutiae_tip"])
        self.minutiae_button.clicked.connect(self.view_minutiae)
        heading.addSpacing(SPACE.sm)
        heading.addWidget(self.minutiae_button)
        results.addLayout(heading)
        grid = QGridLayout()
        grid.setHorizontalSpacing(SPACE.xl)
        grid.setVerticalSpacing(SPACE.xs)
        for col, key in enumerate(("quality_col_metric", "quality_col_before", "quality_col_after",
                                   "quality_col_change")):
            head = label(TEXT[key], size=TYPE.caption, bold=True, role="secondary")
            if col:
                head.setAlignment(Qt.AlignmentFlag.AlignRight)
            grid.addWidget(head, 0, col)
        self.cells: dict[str, tuple] = {}
        for row, (key, text_key) in enumerate(ROWS, start=1):
            grid.addWidget(label(TEXT[text_key], size=TYPE.caption), row, 0)
            cells = tuple(label("—", size=TYPE.caption, bold=col == 1) for col in range(3))
            for col, cell in enumerate(cells, start=1):
                cell.setAlignment(Qt.AlignmentFlag.AlignRight)
                grid.addWidget(cell, row, col)
            self.cells[key] = cells
        grid.setColumnStretch(4, 1)
        results.addLayout(grid)
        self.pair_view = PairView()
        results.addWidget(self.pair_view, 1)
        self.coverage = label("", size=TYPE.caption, role="secondary")
        self.coverage.setWordWrap(True)
        results.addWidget(self.coverage)
        self.status = label("", size=TYPE.caption, bold=True)
        self.status.setWordWrap(True)
        results.addWidget(self.status)
        self.note = label(TEXT["matching_help"], size=TYPE.caption, role="secondary")
        self.note.setWordWrap(True)
        results.addWidget(self.note)
        column.addWidget(self.results_card, 1)
        self._refresh()

    # State -----------------------------------------------------------------
    @property
    def outcome(self) -> MatchOutcome | None:
        return self._outcome

    @property
    def running(self) -> bool:
        return self._task is not None

    @property
    def algorithm(self) -> str:
        return self.algorithm_combo.currentData()

    def set_algorithm(self, algorithm: str) -> None:
        self.algorithm_combo.setCurrentIndex(self.algorithm_combo.findData(algorithm))

    @property
    def reference_exclusion(self) -> np.ndarray | None:
        return self._reference_exclusion

    @property
    def minutiae_running(self) -> bool:
        return self._minutiae_task is not None

    def _invalidate(self) -> None:
        """Any input change retires running and finished matches and their drawings."""
        self._generation += 1
        self._task = None
        self._outcome = None
        self._minutiae_task = None
        self.minutiae_image = None

    def set_result(self, result, features=None) -> None:
        if result is self._result and features is self._features:
            return
        self._result = result
        self._features = features
        self._invalidate()
        self._refresh()

    def set_reference(self, image: np.ndarray | None) -> None:
        self._reference_image = None if image is None else np.array(image, np.uint8, copy=True)
        # A new reference starts unverified: True marks unverified pixels.
        self._reference_exclusion = None if image is None else np.ones(image.shape, bool)
        self._invalidate()
        self._refresh()

    def set_reference_exclusion(self, exclusion_mask: np.ndarray) -> None:
        if self._reference_image is None:
            return
        mask = np.asarray(exclusion_mask)
        if mask.dtype != np.bool_ or mask.shape != self._reference_image.shape:
            raise ValueError("Reference mask must be a boolean array aligned with the reference")
        self._reference_exclusion = mask.copy()
        self._invalidate()
        self._refresh()

    # Actions ---------------------------------------------------------------
    def choose_reference(self) -> None:
        folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.PicturesLocation)
        path, _ = QFileDialog.getOpenFileName(self, TEXT["matching_reference_dialog"], folder, IMAGE_FILTER)
        if path:
            self.load_reference(path)

    def load_reference(self, path: str) -> bool:
        from src.integration import load_grayscale
        try:
            image = load_grayscale(path)
        except Exception as error:  # Paths stay out of the message.
            self.reference_status.setText(TEXT["matching_reference_failed"].format(message=type(error).__name__))
            return False
        self.set_reference(image)
        return True

    def edit_reference_mask(self) -> None:
        if self._reference_image is None or self.running:
            return
        dialog = MaskEditorDialog(self._reference_image, self._reference_exclusion, None, damage_needed=False,
                                  damage_tools=False, title=TEXT["matching_verify_reference"].rstrip("…"),
                                  parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.set_reference_exclusion(dialog.exclusion_mask)

    def _algorithm_changed(self) -> None:
        # Scores from different matchers are not comparable: retire old results.
        self._model_warning = ""
        if self.algorithm == ML:
            _, error = load_ml_model(self.model_path)
            self._model_warning = self._model_error_text(error)
        self._invalidate()
        self._refresh()

    @staticmethod
    def _model_error_text(error: str | None) -> str:
        if error is None:
            return ""
        if error == "missing":
            return TEXT["matching_model_missing"]
        return TEXT["matching_model_failed"].format(message=error)

    @property
    def blocked_reason(self) -> str | None:
        """Why the integration pipeline says this result cannot be matched, if it says so."""
        if self._result is None:
            return None
        from src.integration import Availability
        status = self._result.matching_status
        if status.state == Availability.AVAILABLE:
            return None
        return status.message or TEXT["matching_need_result"]

    def _can_run(self) -> bool:
        return (self._result is not None and self.blocked_reason is None
                and self._reference_image is not None and self._reference_exclusion is not None
                and not self._reference_exclusion.all() and not self.running)

    def start_match(self) -> bool:
        if not self._can_run():
            return False
        model = None
        if self.algorithm == ML:
            # Reload on every run so a model placed in models/ later is picked up.
            model, error = load_ml_model(self.model_path)
            self._model_warning = self._model_error_text(error)
            if model is None:
                self._refresh()
                return False
        self._generation += 1
        self._outcome = None
        task = _MatchTask(self._generation, self._result.restoration,
                          self._reference_image, self._reference_exclusion.copy(), self.algorithm, model)
        task.signals.finished.connect(self._finished)
        task.signals.failed.connect(self._failed)
        self._task = task
        self._inflight[task.generation] = task
        self._refresh()
        QThreadPool.globalInstance().start(task)
        return True

    def _finished(self, generation: int, outcome: MatchOutcome) -> None:
        self._inflight.pop(generation, None)
        if generation != self._generation:
            return  # Inputs changed while matching; the result describes old inputs.
        self._task = None
        self._outcome = outcome
        self._refresh()
        self.match_finished.emit()

    def _failed(self, generation: int, message: str) -> None:
        self._inflight.pop(generation, None)
        if generation != self._generation:
            return
        self._task = None
        self._refresh()
        self.status.setText(TEXT["matching_failed"].format(message=message))
        self.match_finished.emit()

    def view_minutiae(self) -> bool:
        """Draw the shown comparison off the GUI thread; opens a dialog when done."""
        outcome = self._outcome
        if outcome is None or self.running or self.minutiae_running or outcome.probe is None:
            return False
        task = _MinutiaeTask(self._generation, outcome)
        task.signals.finished.connect(self._minutiae_finished)
        task.signals.failed.connect(self._minutiae_failed)
        self._minutiae_task = task
        self._minutiae_inflight[task.generation] = task
        self._refresh()
        QThreadPool.globalInstance().start(task)
        return True

    def _minutiae_current(self, generation: int) -> bool:
        task = self._minutiae_inflight.pop(generation, None)
        return task is not None and task is self._minutiae_task and generation == self._generation

    def _minutiae_finished(self, generation: int, rgb: np.ndarray) -> None:
        if not self._minutiae_current(generation):
            return  # The comparison changed while drawing.
        self._minutiae_task = None
        self.minutiae_image = rgb
        self._refresh()
        if self.show_dialogs:
            self.minutiae_dialog = MinutiaeDialog(rgb, self._outcome.algorithm, self)
            self.minutiae_dialog.open()

    def _minutiae_failed(self, generation: int, message: str) -> None:
        if not self._minutiae_current(generation):
            return
        self._minutiae_task = None
        self._refresh()
        self.status.setText(TEXT["matching_minutiae_failed"].format(message=message))

    def _show_side(self, side: str) -> None:
        self._side = side
        self._refresh_view()

    # Presentation ------------------------------------------------------------
    def _refresh(self) -> None:
        image, exclusion = self._reference_image, self._reference_exclusion
        if image is None:
            self.reference_status.setText(TEXT["matching_no_reference"])
        else:
            height, width = image.shape
            verified = float((~exclusion).mean())*100
            key = "matching_reference_unverified" if not verified else "matching_reference_verified"
            self.reference_status.setText(TEXT[key].format(width=width, height=height, percent=verified))
        self.reference_preview.set_image(image, exclusion)
        self.verify_button.setEnabled(image is not None and not self.running)
        self.open_button.setEnabled(not self.running)
        self.algorithm_combo.setEnabled(not self.running)
        self.model_status.setText(self._model_warning)
        self.model_status.setStyleSheet(f"color: {COLORS.error};" if self._model_warning else "")
        self.model_status.setVisible(bool(self._model_warning))
        self.note.setText(TEXT["matching_help_ml" if self.algorithm == ML else "matching_help"])
        self.run_button.setEnabled(self._can_run())
        self.run_button.setText(TEXT["matching_running" if self.running else "matching_run"])
        self.minutiae_button.setEnabled(self._outcome is not None and not self.running
                                        and not self.minutiae_running)
        self.minutiae_button.setText(TEXT["matching_minutiae_rendering" if self.minutiae_running
                                          else "matching_view_minutiae"])

        if self.running:
            status = TEXT["matching_running"]
        elif self._result is None:
            status = TEXT["matching_need_result"]
        elif self.blocked_reason is not None:
            status = TEXT["matching_blocked"].format(message=self.blocked_reason)
        elif image is None or exclusion.all():
            status = TEXT["matching_need_reference"]
        elif self._model_warning and self.algorithm == ML:
            status = self._model_warning
        elif self._outcome is None:
            status = TEXT["matching_ready"]
        else:
            status = self._outcome.comparison.skip_reason or ""
            if "minutiae required" in status:
                status = TEXT["matching_too_few_minutiae"].format(reason=status)
        self.status.setText(status)
        self._refresh_coverage()
        self._refresh_cells()
        self._refresh_view()

    def _refresh_cells(self) -> None:
        comparison = None if self._outcome is None else self._outcome.comparison
        center = None
        if self._result is not None:
            height, width = self._result.restoration.request.image.shape
            center = np.array([[width/2, height/2]])

        def values(stage):
            empty = dict.fromkeys(("detected", "matched", "score", "rotation", "shift"))
            if stage is None:
                return empty
            empty["detected"] = None if stage.features.extraction.skipped else stage.detected_count
            result = stage.match
            if result.skipped:
                return empty
            alignment = result.alignment
            shift = None
            if alignment is not None and center is not None:
                # Displacement of the probe's center: the translation alone
                # depends on the rotation, which turns about the image origin.
                c, s = np.cos(alignment.angle), np.sin(alignment.angle)
                x, y = center[0]
                moved = (c*x - s*y + alignment.dx, s*x + c*y + alignment.dy)
                shift = float(np.hypot(moved[0]-x, moved[1]-y))
            return dict(empty, matched=stage.matched_count, score=result.similarity,
                        rotation=None if alignment is None else degrees(alignment.angle), shift=shift)

        before = values(None if comparison is None else comparison.before)
        after = values(None if comparison is None else comparison.after)
        formats = {"score": "{:.1f}", "rotation": "{:+.1f}°", "shift": "{:.1f} px"}
        for key, cells in self.cells.items():
            if key == "decision":
                continue
            fmt = formats.get(key, "{:,}")
            pair = (before[key], after[key])
            for cell, value in zip(cells, pair):
                cell.setText("—" if value is None else fmt.format(value))
            cells[2].setStyleSheet("")
            if key in ("rotation", "shift", "detected") or None in pair:
                # Alignments and detection counts are descriptive; more
                # detections are not better by themselves.
                cells[2].setText("—")
                continue
            delta = pair[1]-pair[0]
            text = ("{:.1f}" if key == "score" else "{:,}").format(abs(delta))
            cells[2].setText(("+" if delta >= 0 else "−") + text)
            if key in ("matched", "score") and abs(delta) > 1e-12:
                cells[2].setStyleSheet(f"color: {'#13866A' if delta > 0 else COLORS.error};")
        self._refresh_decisions()
        if comparison is not None:
            for key, stage in (("before", comparison.before), ("after", comparison.after)):
                if not stage.match.skipped and stage.match.alignment is None:
                    self.cells["rotation"][0 if key == "before" else 1].setText(TEXT["matching_no_alignment"])

    def _refresh_coverage(self) -> None:
        """Verified pixel fractions that matching actually uses, from real results only."""
        if self._result is None:
            self.coverage.setText("")
            return
        if self._outcome is not None:
            comparison = self._outcome.comparison
            self.coverage.setText(TEXT["matching_coverage_line"].format(
                probe=f"{comparison.verified_fraction*100:.1f}%",
                reference=f"{comparison.reference_verified_fraction*100:.1f}%"))
            return
        self.coverage.setText(TEXT["matching_coverage_line_pending"].format(probe=f"{self._result.coverage*100:.1f}%"))

    def _refresh_decisions(self) -> None:
        """ML decision from model.accepts() per side; the classical matcher makes none."""
        cells = self.cells["decision"]
        outcome = self._outcome
        for col, stage_name in enumerate(("before", "after")):
            cell = cells[col]
            cell.setStyleSheet("")
            if outcome is None or outcome.model is None:
                cell.setText("—")
                continue
            match = getattr(outcome.comparison, stage_name).match
            key = ml_decision(outcome.model, match)
            weak = key == "matching_decision_match" and len(match.pairs) < WEAK_EVIDENCE_PAIRS
            cell.setText(TEXT["matching_decision_weak"].format(pairs=len(match.pairs)) if weak else TEXT[key])
            if weak:
                cell.setStyleSheet(f"color: {COLORS.warning};")
            elif key == "matching_decision_match":
                cell.setStyleSheet("color: #13866A;")
            elif key == "matching_decision_no_match":
                cell.setStyleSheet(f"color: {COLORS.error};")
        cells[2].setText("—")
        cells[2].setStyleSheet("")

    def _refresh_view(self) -> None:
        if self._result is None:
            self.pair_view.set_images(None, self._reference_image,
                                      captions=("", TEXT["matching_reference_caption"]))
            return
        restoration = self._result.restoration
        before = self._side == "before"
        probe_image = restoration.request.image if before else restoration.restored
        side_text = TEXT["matching_show_before" if before else "matching_show_after"]
        captions = (TEXT["matching_probe_caption"].format(side=side_text), TEXT["matching_reference_caption"])
        if self._outcome is None:
            self.pair_view.set_images(probe_image, self._reference_image, captions=captions)
            return
        comparison = self._outcome.comparison
        stage = comparison.before if before else comparison.after
        result = stage.match
        # Pair indices refer to the descriptor-bearing minutiae on both sides.
        features = stage.features.extraction.features
        reference = comparison.reference.extraction.features
        probe_points = [] if features is None else [(m.x, m.y) for m in features.minutiae]
        reference_points = [] if reference is None else [(m.x, m.y) for m in reference.minutiae]
        # A skipped stage was never compared: show no count rather than zero pairs.
        count = (TEXT["matching_decision_insufficient"] if stage.matched_count is None
                 else f"{stage.matched_count:,} {TEXT['matching_pairs']}")
        self.pair_view.set_images(probe_image, self._reference_image, probe_points, reference_points,
                                  result.pairs, captions=(captions[0] + " · " + count, captions[1]))


class PreviewView(QWidget):
    """Reference preview; unverified pixels are dimmed, like the mask editor."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._image = QImage()
        self.setMinimumSize(200, 160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    @property
    def has_image(self) -> bool:
        return not self._image.isNull()

    def set_image(self, gray: np.ndarray | None, exclusion: np.ndarray | None) -> None:
        if gray is None:
            self._image = QImage()
        else:
            shown = gray.astype(np.float32)
            if exclusion is not None:
                shown[exclusion] = shown[exclusion]*.35 + 255*.65*.5
            self._image = _gray_image(np.clip(shown, 0, 255).astype(np.uint8))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = QRectF(self.rect())
        painter.setBrush(color(COLORS.canvas))
        painter.setPen(QPen(color(COLORS.surface_border), 1))
        painter.drawRoundedRect(area.adjusted(.5, .5, -.5, -.5), 12, 12)
        if self._image.isNull():
            painter.setFont(font(TYPE.caption))
            painter.setPen(color(COLORS.text_secondary))
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, TEXT["matching_no_reference"])
            return
        scale = min(area.width()/self._image.width(), area.height()/self._image.height())
        width, height = self._image.width()*scale, self._image.height()*scale
        target = QRectF(area.center().x()-width/2, area.center().y()-height/2, width, height)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, scale < 1)
        painter.drawImage(target, self._image)
