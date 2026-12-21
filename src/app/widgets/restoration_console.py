"""Integrated manual preparation surface; capabilities require real bindings."""
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QButtonGroup, QGridLayout, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from src.common.contracts import DamageType, RestorationRequest, Severity
from src.integration import Availability
from src.app.state import ModuleAvailability
from src.app.text import DAMAGE_LABELS, SEVERITY_LABELS, TEXT
from src.app.theme import COLORS, DEPTH, LAYOUT, SPACE, TYPE, color
from src.app.widgets.damage_samples import DamageSampleButton
from src.app.widgets.icons import make_icon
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


class RestorationControls(Card):
    def __init__(self, modules: ModuleAvailability | None = None):
        super().__init__(radius=LAYOUT.console_radius, surface="console")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._compact = None
        self._busy = False
        self._source_image = None
        self._source_mask = None
        self._prepared_request = None
        self._mask_editor = None
        self._restoration_handler = None
        outer = QVBoxLayout(self)
        outer.setSpacing(SPACE.md)
        self._strip = False
        self.header_widget = QWidget()
        header = QHBoxLayout(self.header_widget)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(SPACE.lg)
        titles = QVBoxLayout()
        titles.setSpacing(SPACE.xs)
        titles.addWidget(label(TEXT["controls_title"], size=TYPE.subheading, bold=True))
        description = label(TEXT["manual_description"], size=TYPE.caption, role="secondary")
        description.setWordWrap(True)
        titles.addWidget(description)
        header.addLayout(titles, 1)
        module_info = QVBoxLayout()
        module_info.setSpacing(SPACE.xs)
        available = modules is not None and modules.classification == Availability.AVAILABLE
        self.classification_status = label(TEXT["classification_api_ready" if available else "classification_api_pending"],
                                           size=TYPE.caption, bold=True)
        self.model_status = label(TEXT["console_model_pending"], size=TYPE.caption, role="secondary")
        for widget in (self.classification_status, self.model_status):
            widget.setWordWrap(True)
            widget.setAlignment(Qt.AlignmentFlag.AlignRight)
            widget.setToolTip(TEXT["classification_requirements"])
            module_info.addWidget(widget)
        header.addLayout(module_info, 1)
        outer.addWidget(self.header_widget)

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
        self._field_grid = QGridLayout()
        self._field_grid.setHorizontalSpacing(SPACE.md)
        self._field_grid.setVerticalSpacing(SPACE.sm)
        outer.addLayout(self._field_grid)
        notes = QHBoxLayout()
        notes.setSpacing(SPACE.lg)
        self.note = label("", size=TYPE.caption, role="secondary")
        self.note.setWordWrap(True)
        notes.addWidget(self.note, 1)
        self.summary = label(TEXT["focus_summary_pending"], size=TYPE.caption, bold=True)
        self.summary.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.summary.hide()
        notes.addWidget(self.summary, 1)
        self.texture_note = label(TEXT["texture_note"], size=TYPE.small, role="secondary")
        self.texture_note.setWordWrap(True)
        self.texture_note.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        notes.addWidget(self.texture_note, 1)
        outer.addLayout(notes)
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
        self.severity.setEnabled(not self._busy and self.damage.currentData() != DamageType.CLEAN)
        for button in self.damage_buttons.values():
            button.setEnabled(not self._busy)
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
        self.note.setText(TEXT[reason])
        self.restore_button.setAccessibleDescription(TEXT[reason])
        self.mask_button.setAccessibleDescription(TEXT[mask_reason])
        for button in (*self.damage_buttons.values(), self.mask_button, self.restore_button):
            button.setCursor(Qt.CursorShape.PointingHandCursor if button.isEnabled()
                             else Qt.CursorShape.ArrowCursor)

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

    @property
    def strip(self) -> bool:
        return self._strip

    def set_strip(self, strip: bool) -> None:
        """Focus view: keep only the control row and a one-line analysis summary."""
        self._strip = bool(strip)
        for widget in (self.header_widget, self.damage_group):
            widget.setVisible(not self._strip)
        self.texture_note.setVisible(not self._strip and not getattr(self, "_column", False))
        self.summary.setVisible(self._strip)
        self.updateGeometry()

    def set_summary(self, text: str) -> None:
        self.summary.setText(text)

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
