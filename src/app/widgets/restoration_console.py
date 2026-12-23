"""Preparation surface: automatic or manual labels; capabilities require real bindings."""
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup, QGridLayout, QHBoxLayout, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from src.common.contracts import DamageType, RestorationRequest, Severity
from src.integration import Availability
from src.app.state import ModuleAvailability
from src.app.text import DAMAGE_LABELS, SEVERITY_LABELS, TEXT
from src.app.theme import COLORS, DEPTH, LAYOUT, SPACE, TYPE, color
from src.app.widgets.damage_samples import DamageSampleButton
from src.app.widgets.icons import make_icon
from src.app.widgets.probability_bars import ProbabilityBars
from src.app.widgets.primitives import Card, SelectionCombo, action, label


class EnumSelectionCombo(SelectionCombo):
    """Restore enum types after Qt's QVariant converts StrEnum to plain strings."""

    def __init__(self, enum_type, parent=None):
        super().__init__(parent)
        self.enum_type = enum_type

    def itemData(self, index, role=Qt.ItemDataRole.UserRole):
        value = super().itemData(index, role)
        return self.enum_type(value) if role == Qt.ItemDataRole.UserRole and value is not None else value

    def currentData(self, role=Qt.ItemDataRole.UserRole):
        return self.itemData(self.currentIndex(), role)


MODE_AUTOMATIC, MODE_MANUAL = "automatic", "manual"
ENGINE_LEARNED, ENGINE_CLASSICAL = "learned", "classical"
DETECTION_ROWS = ("damage", "severity", "confidence", "localization", "method")


class RestorationControls(Card):
    mode_changed = Signal(str)
    engine_changed = Signal(str)
    results_requested = Signal()

    def __init__(self, modules: ModuleAvailability | None = None):
        super().__init__(radius=LAYOUT.console_radius, surface="console")
        self._mode = MODE_MANUAL
        self._automatic_enabled = False
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._compact = None
        self._busy = False
        self._source_image = None
        self._source_mask = None
        self._prepared_request = None
        self._mask_editor = None
        self._restoration_handler = None
        self._result_ready = False
        outer = QVBoxLayout(self)
        outer.setSpacing(SPACE.md)
        self._strip = False
        self.header_widget = QWidget()
        header = QHBoxLayout(self.header_widget)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(SPACE.md)
        titles = QVBoxLayout()
        titles.setSpacing(SPACE.xs)
        titles.addWidget(label(TEXT["controls_title"], size=TYPE.subheading, bold=True))
        self.description = label(TEXT["manual_description"], size=TYPE.caption, role="secondary")
        self.description.setWordWrap(True)
        titles.addWidget(self.description)
        header.addLayout(titles, 1)
        available = modules is not None and modules.classification == Availability.AVAILABLE
        # Module and model readiness; shown in wide layouts, otherwise in the
        # Automatic Detection tooltip and the detection status line.
        self.module_info = QWidget()
        module_info = QVBoxLayout(self.module_info)
        module_info.setContentsMargins(0, 0, 0, 0)
        module_info.setSpacing(SPACE.xs)
        self.classification_status = label(TEXT["classification_api_ready" if available else "classification_api_pending"],
                                           size=TYPE.caption, bold=True)
        self.model_status = label(TEXT["console_model_pending"], size=TYPE.caption, role="secondary")
        for widget in (self.classification_status, self.model_status):
            widget.setWordWrap(True)
            widget.setAlignment(Qt.AlignmentFlag.AlignRight)
            widget.setToolTip(TEXT["classification_requirements"])
            module_info.addWidget(widget)
        header.addWidget(self.module_info, 1)

        # Automatic / manual mode, in the header row to keep the console short.
        self.mode_widget = QWidget()
        self.mode_widget.setAccessibleName(TEXT["mode_title"])
        mode_row = QHBoxLayout(self.mode_widget)
        mode_row.setContentsMargins(0, 0, 0, 0)
        mode_row.setSpacing(SPACE.xs)
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self.mode_buttons = {}
        for key, text_key, help_key in ((MODE_AUTOMATIC, "mode_automatic", "mode_automatic_help"),
                                        (MODE_MANUAL, "mode_manual", "mode_manual_help")):
            button = QPushButton(TEXT[text_key])
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setAccessibleName(TEXT[text_key])
            button.setToolTip(TEXT[help_key])
            button.setAccessibleDescription(TEXT[help_key])
            button.setStyleSheet(
                f"QPushButton {{ border: 1px solid {COLORS.surface_border}; border-radius: 8px; padding: 5px 10px;"
                f" background: transparent; font-weight: 600; }}"
                f"QPushButton:checked {{ background: {COLORS.blue}; color: {COLORS.on_primary};"
                f" border-color: {COLORS.blue}; }}"
                f"QPushButton:disabled {{ color: {COLORS.text_secondary}; }}")
            button.clicked.connect(lambda checked=False, mode=key: self.set_mode(mode))
            self._mode_group.addButton(button)
            self.mode_buttons[key] = button
            mode_row.addWidget(button)
        self.mode_buttons[MODE_MANUAL].setChecked(True)
        self.mode_buttons[MODE_AUTOMATIC].setEnabled(False)
        self.mode_buttons[MODE_AUTOMATIC].setToolTip(TEXT["mode_automatic_unavailable"])
        header.addWidget(self.mode_widget, 0, Qt.AlignmentFlag.AlignVCenter)
        outer.addWidget(self.header_widget)

        # Detection readout. Manual Selection shows only what the controls do
        # not: localization and the restoration method.
        self.detection_widget = QWidget()
        self.detection_widget.setAccessibleName(TEXT["detection_title"])
        detection = QGridLayout(self.detection_widget)
        detection.setContentsMargins(0, 0, 0, 0)
        detection.setHorizontalSpacing(SPACE.md)
        detection.setVerticalSpacing(2)
        self._detection_grid = detection
        self.detection_values = {}
        self._detection_captions = {}
        for key in DETECTION_ROWS:
            self._detection_captions[key] = label(TEXT["detection_" + key], size=TYPE.caption, role="secondary")
            value = label("—", size=TYPE.caption, bold=True)
            value.setWordWrap(True)
            self.detection_values[key] = value
        detection.setColumnStretch(1, 1)
        detection.setColumnStretch(3, 1)
        self.detection_status = label("", size=TYPE.caption, role="secondary")
        self.detection_status.setWordWrap(True)
        self.probability_bars = ProbabilityBars()
        self.probability_bars.hide()
        self._detection_layout = None
        outer.addWidget(self.detection_widget)

        self.damage = EnumSelectionCombo(DamageType)
        self.damage.setAccessibleName(TEXT["damage_type"])
        self.damage.setAccessibleDescription(TEXT["damage_gallery_help"])
        self.damage.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.damage.setMinimumWidth(110)
        for member in DamageType:
            self.damage.addItem(DAMAGE_LABELS[member.value], member)
        self.damage_group = QWidget()
        self.damage_group.setAccessibleName(TEXT["damage_type"])
        self.damage_group.setAccessibleDescription(TEXT["damage_gallery_help"])
        damage_column = QVBoxLayout(self.damage_group)
        damage_column.setContentsMargins(0, 0, 0, 0)
        damage_column.setSpacing(SPACE.sm)
        self.damage.setMinimumHeight(LAYOUT.control_min_height)
        self.damage_field = self._field(TEXT["damage_type"], self.damage)
        self._sample_grid = QGridLayout()
        self._sample_grid.setSpacing(SPACE.sm)
        self.damage_buttons = {}
        self._damage_group = QButtonGroup(self)
        self._damage_group.setExclusive(True)
        for index, member in enumerate(DamageType):
            button = DamageSampleButton(member)
            self.damage_buttons[member] = button
            self._damage_group.addButton(button)
            button.clicked.connect(lambda checked=False, choice=index: self.damage.setCurrentIndex(choice))
            button.focus_step.connect(self._move_damage_focus)
        damage_column.addLayout(self._sample_grid)
        self.severity = EnumSelectionCombo(Severity)
        self.severity.setAccessibleName(TEXT["severity"])
        self.severity_group = self._field(TEXT["severity"], self.severity)

        self.mask_group = QWidget()
        self._mask_grid = QGridLayout(self.mask_group)
        self._mask_grid.setContentsMargins(0, 0, 0, 0)
        self._mask_grid.setHorizontalSpacing(SPACE.sm)
        self._mask_grid.setVerticalSpacing(SPACE.sm)
        self._mask_icon = label("")
        self._mask_icon.setPixmap(make_icon("layers").pixmap(28, 28))
        self._mask_copy = QWidget()
        mask_copy = QVBoxLayout(self._mask_copy)
        mask_copy.setContentsMargins(0, 0, 0, 0)
        mask_copy.setSpacing(SPACE.xs)
        mask_copy.addWidget(label(TEXT["verification"], size=TYPE.caption, bold=True))
        self.mask_status = label(TEXT["mask_pending"], size=TYPE.caption, role="secondary")
        self.mask_status.setWordWrap(True)
        mask_copy.addWidget(self.mask_status)
        self.mask_button = action(TEXT["mask_edit"], enabled=False)
        self.restore_button = action(TEXT["restore_action"], primary=True, enabled=False)
        self.restore_button.setIcon(make_icon("restore", COLORS.on_primary))
        self.restore_button.setMinimumSize(LAYOUT.console_action_width, LAYOUT.console_action_height)
        self.mask_button.clicked.connect(self._edit_mask)
        self.restore_button.clicked.connect(self._restore)
        from src.restoration.adaptive_restorer import learned_available, learned_enabled
        self.engine = SelectionCombo()
        self.engine.setAccessibleName(TEXT["engine"])
        self.engine.setToolTip(TEXT["engine_help"])
        self.engine.addItem(TEXT["engine_learned"], ENGINE_LEARNED)
        self.engine.addItem(TEXT["engine_classical"], ENGINE_CLASSICAL)
        if not learned_available():
            item = self.engine.model().item(0)
            if item is not None:
                item.setEnabled(False)
            self.engine.setToolTip(TEXT["engine_unavailable"])
        self.engine.setCurrentIndex(0 if learned_enabled() and learned_available() else 1)
        self.engine.currentIndexChanged.connect(self._engine_changed)
        # Shrinks with the header in narrow windows instead of forcing a scroll bar.
        self.engine.setSizeAdjustPolicy(SelectionCombo.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.engine.setMinimumContentsLength(16)
        self._field_grid = QGridLayout()
        self._field_grid.setHorizontalSpacing(SPACE.md)
        self._field_grid.setVerticalSpacing(SPACE.sm)
        outer.addLayout(self._field_grid)
        notes = QHBoxLayout()
        notes.setSpacing(SPACE.lg)
        self.note = label("", size=TYPE.caption, bold=True)
        self.note.setWordWrap(True)
        self.quick_button = action("Preview", primary=True, enabled=False)
        self.quick_button.setToolTip("One-click preview for the 96 × 103 teaching dataset. No mask required.")
        self.quick_button.clicked.connect(self._quick_preview)
        notes.addWidget(self.quick_button)
        notes.addWidget(self.note, 1)
        self.summary = label(TEXT["focus_summary_pending"], size=TYPE.caption, bold=True)
        self.summary.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.summary.hide()
        notes.addWidget(self.summary, 1)
        self.texture_note = label(TEXT["texture_note"], size=TYPE.small, role="secondary")
        self.texture_note.setWordWrap(True)
        self.texture_note.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        notes.addWidget(self.texture_note, 1)
        notes.addWidget(self.engine, 0, Qt.AlignmentFlag.AlignVCenter)
        outer.addLayout(notes)
        self.results_button = action(TEXT["results_next"], primary=True)
        self.results_button.setToolTip(TEXT["results_next_help"])
        self.results_button.setAccessibleDescription(TEXT["results_next_help"])
        self.results_button.clicked.connect(self.results_requested)
        self.results_button.hide()
        outer.addWidget(self.results_button)
        self.damage.currentIndexChanged.connect(self._damage_changed)
        self.severity.currentIndexChanged.connect(self._selection_changed)
        self._damage_changed()
        self.set_compact(False)

    @staticmethod
    def _field(title: str, widget: QWidget) -> QWidget:
        group = QWidget()
        row = QHBoxLayout(group)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(SPACE.md)
        caption = label(title, bold=True)
        caption.setBuddy(widget)
        row.addWidget(caption)
        widget.setMinimumHeight(LAYOUT.control_min_height)
        row.addWidget(widget, 1)
        return group

    @property
    def source_image(self):
        return self._source_image

    @property
    def prepared_request(self) -> RestorationRequest | None:
        return self._prepared_request

    def set_source(self, image: np.ndarray | None, *, exclusion_mask: np.ndarray | None = None) -> None:
        if image is not None:
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
                raise TypeError("Expected a grayscale uint8 source")
            if image.ndim != 2 or not image.size:
                raise ValueError("Expected a nonempty grayscale source")
            if exclusion_mask is None:
                exclusion_mask = np.ones(image.shape, bool)
            if not isinstance(exclusion_mask, np.ndarray) or exclusion_mask.dtype != np.bool_:
                raise TypeError("Expected a boolean exclusion mask")
            if exclusion_mask.shape != image.shape:
                raise ValueError("Exclusion mask must match the source")
            if image.flags.writeable:
                image = np.frombuffer(image.tobytes(), np.uint8).reshape(image.shape)
            if exclusion_mask.flags.writeable:
                exclusion_mask = np.frombuffer(exclusion_mask.tobytes(), np.bool_).reshape(image.shape)
        elif exclusion_mask is not None:
            raise ValueError("A mask requires a source")
        self._source_image, self._source_mask = image, exclusion_mask
        self._prepared_request = None
        self._update_availability()

    def bind_actions(self, *, mask_editor: Callable[[], None] | None = None,
                     restoration: Callable[[RestorationRequest], None] | None = None) -> None:
        if any(handler is not None and not callable(handler) for handler in (mask_editor, restoration)):
            raise TypeError("Action bindings must be callable or None")
        self._mask_editor, self._restoration_handler = mask_editor, restoration
        self._update_availability()

    def set_prepared_request(self, request: RestorationRequest | None) -> None:
        if request is not None:
            if not isinstance(request, RestorationRequest):
                raise TypeError("Expected a RestorationRequest")
            if self._source_image is None or not np.array_equal(request.image, self._source_image):
                raise ValueError("Prepared request must belong to the current source")
            if request.damage_type != self.damage.currentData() or request.severity != self.severity.currentData():
                raise ValueError("Prepared request must match the current manual selections")
        self._prepared_request = request
        self._update_availability()

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self._update_availability()

    @property
    def busy(self) -> bool:
        return self._busy

    # Automatic / manual mode -------------------------------------------------
    @property
    def mode(self) -> str:
        return self._mode

    @property
    def automatic_enabled(self) -> bool:
        return self._automatic_enabled

    def set_automatic_enabled(self, enabled: bool) -> None:
        """Offer Automatic Detection only when a classifier adapter exists."""
        self._automatic_enabled = bool(enabled)
        self.mode_buttons[MODE_AUTOMATIC].setToolTip(
            TEXT["mode_automatic_help" if enabled else "mode_automatic_unavailable"])
        if not enabled and self._mode == MODE_AUTOMATIC:
            self.set_mode(MODE_MANUAL)
        self._update_availability()

    def set_mode(self, mode: str, *, notify: bool = True) -> None:
        if mode not in (MODE_AUTOMATIC, MODE_MANUAL):
            raise ValueError("Unknown detection mode")
        if mode == MODE_AUTOMATIC and not self._automatic_enabled:
            mode = MODE_MANUAL
        self.mode_buttons[mode].setChecked(True)
        if mode == self._mode:
            return
        self._mode = mode
        self.description.setText(TEXT["automatic_description" if mode == MODE_AUTOMATIC
                                      else "manual_description"])
        self._apply_mode_visibility()
        self._prepared_request = None
        self._update_availability()
        if notify:
            self.mode_changed.emit(mode)

    def _apply_mode_visibility(self) -> None:
        """Automatic mode needs no sample gallery; manual mode needs no AI mirror rows."""
        automatic = self._mode == MODE_AUTOMATIC
        self.damage_group.setVisible(not self._strip and not automatic)
        self._place_detection(automatic)
        # The desktop side column is narrow: readiness moves to tooltips and the status line.
        roomy = not getattr(self, "_column", False)
        self.description.setVisible(roomy)
        self.module_info.setVisible(roomy)
        self.updateGeometry()

    def _place_detection(self, automatic: bool) -> None:
        """Automatic: the AI fields in reading order. Manual: one row, no mirrored fields."""
        if self._detection_layout == automatic:
            return
        self._detection_layout = automatic
        grid = self._detection_grid
        for key in DETECTION_ROWS:
            grid.removeWidget(self._detection_captions[key])
            grid.removeWidget(self.detection_values[key])
        grid.removeWidget(self.detection_status)
        if automatic:
            places = {"damage": (0, 0, 1), "severity": (0, 2, 1), "confidence": (1, 0, 1),
                      "localization": (1, 2, 1), "method": (2, 0, 3)}
        else:
            places = {"localization": (0, 0, 1), "method": (0, 2, 1)}
        for key in DETECTION_ROWS:
            shown = key in places
            self._detection_captions[key].setVisible(shown)
            self.detection_values[key].setVisible(shown)
            if shown:
                row, column, span = places[key]
                grid.addWidget(self._detection_captions[key], row, column)
                grid.addWidget(self.detection_values[key], row, column + 1, 1, span)
        grid.removeWidget(self.probability_bars)
        if automatic:
            # The AI's alternatives sit right under its labels; manual mode has none.
            grid.addWidget(self.probability_bars, 3, 0, 1, 4)
        else:
            self.probability_bars.hide()
        grid.addWidget(self.detection_status, 4 if automatic else 1, 0, 1, 4)

    def set_probabilities(self, probabilities) -> None:
        """Show the classifier's per-class probabilities (Automatic Detection only)."""
        shown = probabilities if self._mode == MODE_AUTOMATIC else None
        self.probability_bars.set_probabilities(shown)

    def set_detection(self, values: dict[str, str], status: str, *, warning: bool = False,
                      changed: bool = False) -> None:
        """Show detection fields exactly as supplied by the workflow; nothing is inferred."""
        for key in DETECTION_ROWS:
            self.detection_values[key].setText(values.get(key) or "—")
        self.detection_status.setText(status)
        self.detection_status.setVisible(bool(status))
        role = "error" if warning else "secondary"
        self.detection_status.setStyleSheet(
            f"color: {COLORS.error};" if warning else (f"color: {COLORS.blue}; font-weight: 600;" if changed else ""))
        self.detection_status.setProperty("role", role)
        self.detection_status.setAccessibleDescription(status)

    def _damage_changed(self) -> None:
        previous = self.severity.currentData()
        members = (Severity.NONE,) if self.damage.currentData() == DamageType.CLEAN else tuple(
            member for member in Severity if member != Severity.NONE)
        blocked = self.severity.blockSignals(True)
        self.severity.clear()
        for member in members:
            self.severity.addItem(SEVERITY_LABELS[member.value], member)
        self.severity.setCurrentIndex(max(0, self.severity.findData(previous)))
        self.severity.blockSignals(blocked)
        for member, button in self.damage_buttons.items():
            selected = member == self.damage.currentData()
            button.setChecked(selected)
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus if selected else Qt.FocusPolicy.ClickFocus)
        self._selection_changed()

    @property
    def engine_name(self) -> str:
        return self.engine.currentData()

    def _engine_changed(self) -> None:
        from src.restoration.adaptive_restorer import set_learned_enabled
        set_learned_enabled(self.engine.currentData() == ENGINE_LEARNED)
        self.engine_changed.emit(self.engine.currentData())
        self._selection_changed()

    def _selection_changed(self) -> None:
        self._prepared_request = None
        self._update_availability()

    def _move_damage_focus(self, step: int) -> None:
        if self._busy:
            return
        buttons = list(self.damage_buttons.values())
        index = next((i for i, button in enumerate(buttons) if button.hasFocus()), self.damage.currentIndex())
        index = (index+step) % len(buttons)
        direction = -1 if step < 0 else 1
        for _ in buttons:
            target = buttons[index]
            if target.isEnabled():
                target.setFocus(Qt.FocusReason.OtherFocusReason)
                target.click()
                return
            index = (index+direction) % len(buttons)

    def _update_availability(self) -> None:
        source = self._source_image is not None
        request = self._prepared_request
        mask = request.exclusion_mask if request is not None else self._source_mask
        verified = int(np.count_nonzero(~mask)) if mask is not None else 0
        self.mask_status.setText(TEXT["console_verified"].format(verified=f"{verified:,}", total=f"{mask.size:,}")
                                 if mask is not None and verified else TEXT["mask_pending"])
        self.damage.setEnabled(not self._busy)
        self.mode_buttons[MODE_MANUAL].setEnabled(not self._busy)
        self.mode_buttons[MODE_AUTOMATIC].setEnabled(not self._busy and self._automatic_enabled)
        self.severity.setEnabled(not self._busy and self.damage.currentData() != DamageType.CLEAN)
        for button in self.damage_buttons.values():
            button.setEnabled(not self._busy)
        self.quick_button.setEnabled(source and not self._busy)
        self.mask_button.setEnabled(source and not self._busy and self._mask_editor is not None)
        mask_reason = ("console_busy" if self._busy else "console_source_pending" if not source
                       else "console_editor_pending" if self._mask_editor is None else "mask_edit")
        self.mask_button.setToolTip(TEXT[mask_reason])
        reason = ("console_busy" if self._busy else "console_source_pending" if not source
                  else "console_restorer_pending" if self._restoration_handler is None
                  else "console_request_pending" if request is None
                  else "mask_pending" if not verified else "console_ready")
        self.restore_button.setEnabled(reason == "console_ready")
        restore_text = TEXT["console_action_busy" if self._busy else "restore_action"]
        self.restore_button.setText(restore_text)
        self.restore_button.setAccessibleName(restore_text)
        self.restore_button.setToolTip(TEXT[reason])
        self.note.setText(TEXT[self._guide_key(reason, source, verified)])
        # The next action stands out: Edit mask until a region is verified.
        mask_next = source and not verified and not self._busy
        if self.mask_button.property("primary") != mask_next:
            self.mask_button.setProperty("primary", mask_next)
            self.mask_button.style().unpolish(self.mask_button)
            self.mask_button.style().polish(self.mask_button)
        self.restore_button.setAccessibleDescription(TEXT[reason])
        self.mask_button.setAccessibleDescription(TEXT[mask_reason])
        for button in (*self.damage_buttons.values(), self.mask_button, self.restore_button):
            button.setCursor(Qt.CursorShape.PointingHandCursor if button.isEnabled()
                             else Qt.CursorShape.ArrowCursor)

    def _guide_key(self, reason: str, source: bool, verified: int) -> str:
        """The next step for the user, in order: open, verify, label, restore."""
        if self._busy or self._restoration_handler is None:
            return reason
        if not source:
            return "guide_open"
        if not verified:
            return "guide_mask"
        if reason != "console_ready":
            return "guide_detect" if self._mode == MODE_AUTOMATIC else reason
        if self._result_ready:
            return "guide_done"
        if self._mode == MODE_MANUAL and self.damage.currentData() == DamageType.CLEAN:
            return "guide_labels"
        return "guide_ready"

    def _quick_preview(self):
        if self._source_image is not None and not self._busy:
            from src.app.widgets.quick_preview import QuickPreview
            dialog = QuickPreview(self._source_image, self.window())
            dialog.exec()
            dialog.deleteLater()

    def _edit_mask(self) -> None:
        if self.mask_button.isEnabled() and self._mask_editor is not None:
            self._mask_editor()

    def _restore(self) -> None:
        if self.restore_button.isEnabled() and self._restoration_handler is not None:
            self._restoration_handler(self._prepared_request)

    def set_compact(self, compact: bool, *, column: bool = False) -> None:
        """compact: narrow window. column: desktop side column, fields in two rows."""
        key = (bool(compact), bool(column) and not compact)
        if self._compact == key:
            return
        self._compact = key
        compact, column = key
        self._column = column
        # The side column is narrow: the texture note moves into a tooltip.
        self.damage_group.setToolTip(TEXT["texture_note"] if column else "")
        self.texture_note.setVisible(not column and not self._strip)
        self.layout().setContentsMargins(SPACE.panel, SPACE.lg, SPACE.panel, SPACE.lg)
        self.layout().setSpacing(SPACE.sm)
        for widget in (self.damage_group, self.damage_field, self.severity_group, self.mask_group,
                       self.restore_button):
            self._field_grid.removeWidget(widget)
        for button in self.damage_buttons.values():
            self._sample_grid.removeWidget(button)
        columns = 3 if compact else 6
        for index, button in enumerate(self.damage_buttons.values()):
            button.set_compact(compact, columns=columns)
            self._sample_grid.addWidget(button, index//columns, index % columns)
        for column in range(6):
            self._sample_grid.setColumnStretch(column, 1 if column < columns else 0)
        center = Qt.AlignmentFlag.AlignVCenter
        if compact or column:
            self._field_grid.addWidget(self.damage_group, 0, 0, 1, 2)
            self._field_grid.addWidget(self.damage_field, 1, 0, center)
            self._field_grid.addWidget(self.severity_group, 1, 1, center)
            self._field_grid.addWidget(self.mask_group, 2, 0, center)
            self._field_grid.addWidget(self.restore_button, 2, 1, center)
            stretches = (3, 2, 0, 0) if column else (1, 1, 0, 0)
        else:
            # One control row under the gallery keeps the console short enough
            # for the whole workspace to fit on a desktop screen.
            self._field_grid.addWidget(self.damage_group, 0, 0, 1, 4)
            self._field_grid.addWidget(self.damage_field, 1, 0, center)
            self._field_grid.addWidget(self.severity_group, 1, 1, center)
            self._field_grid.addWidget(self.mask_group, 1, 2, center)
            self._field_grid.addWidget(self.restore_button, 1, 3, center)
            stretches = (1, 1, 3, 1)
        for column, stretch in enumerate(stretches):
            self._field_grid.setColumnStretch(column, stretch)
        for widget in (self._mask_icon, self._mask_copy, self.mask_button):
            self._mask_grid.removeWidget(widget)
        self._mask_grid.addWidget(self._mask_icon, 0, 0)
        self._mask_grid.addWidget(self._mask_copy, 0, 1)
        stacked = compact
        self._mask_grid.addWidget(self.mask_button, 1 if stacked else 0,
                                 0 if stacked else 2, 1, 2 if stacked else 1)
        self._mask_grid.setColumnStretch(1, 1)
        self.restore_button.setMinimumHeight(LAYOUT.control_min_height if compact else LAYOUT.console_action_height)
        self._apply_mode_visibility()

    @property
    def strip(self) -> bool:
        return self._strip

    def set_strip(self, strip: bool) -> None:
        """Focus view: keep only the control row and a one-line analysis summary."""
        self._strip = bool(strip)
        for widget in (self.header_widget, self.damage_group, self.detection_widget):
            widget.setVisible(not self._strip)
        self._apply_mode_visibility()
        self.texture_note.setVisible(not self._strip and not getattr(self, "_column", False))
        self.summary.setVisible(self._strip)
        self.updateGeometry()

    def set_summary(self, text: str) -> None:
        self.summary.setText(text)

    def set_result_ready(self, ready: bool) -> None:
        """Show the way to the results once a restoration has finished."""
        self._result_ready = bool(ready)
        self.results_button.setVisible(self._result_ready)
        self._update_availability()

    def _render_surface(self) -> None:
        super()._render_surface()
        painter = QPainter(self._surface_cache)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(DEPTH.inset_x+5, DEPTH.inset_top+5,
                                           -DEPTH.inset_x-5, -DEPTH.inset_bottom-5)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color(COLORS.light_rim, 210), 1))
        painter.drawRoundedRect(rect, LAYOUT.console_radius-4, LAYOUT.console_radius-4)
        painter.end()
