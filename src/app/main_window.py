"""Light English desktop foundation, with bounded decorative motion and preview."""
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QFontMetrics, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QFrame, QGridLayout, QHBoxLayout, QMainWindow, QMessageBox, QScrollArea,
    QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)
from src.integration import Availability
from src.app.motion import MotionClock
from src.app.pages.command_center import CommandCenter
from src.app.pages.matching_page import MatchingPage
from src.app.pages.quality_page import QualityPage
from src.app.pages.restoration_page import RestorationPage
from src.app.state import ModuleAvailability, inspect_modules
from src.app.text import TEXT
from src.app.theme import COLORS, LAYOUT, SPACE, TYPE, font
from src.app.widgets.animated_background import AnimatedBackground
from src.app.widgets.animated_logo import FingerprintGeometry
from src.app.widgets.brand import BrandEmblem, GradientTitle, ReadyBadge, Wordmark
from src.app.widgets.icons import make_icon
from src.app.widgets.navigation import NavigationRail
from src.app.widgets.primitives import Card, label


class WorkspaceHeader(Card):
    help_requested = Signal()

    def __init__(self, clock: MotionClock, geometry: FingerprintGeometry | None = None):
        super().__init__(radius=LAYOUT.header_radius, surface="header")
        self.setObjectName("Header")
        self._compact = False
        self._show_warning = False
        self._density_key = None
        self._outer = QVBoxLayout(self)
        self._outer.setSpacing(SPACE.sm)
        self._row = QHBoxLayout()
        self._row.setSpacing(SPACE.lg)

        brand = QHBoxLayout()
        brand.setSpacing(SPACE.md)
        self.brand_emblem = BrandEmblem(clock, FingerprintGeometry() if geometry is None else geometry)
        self.brand_icon = self.brand_emblem.logo
        brand.addWidget(self.brand_emblem, 0, Qt.AlignmentFlag.AlignVCenter)
        self.brand_name = Wordmark()
        brand.addWidget(self.brand_name, 0, Qt.AlignmentFlag.AlignVCenter)
        self._row.addLayout(brand)

        separator = QFrame()
        separator.setObjectName("Divider")
        separator.setFixedSize(LAYOUT.border_width, SPACE.xxl)
        self._row.addWidget(separator)
        titles = QVBoxLayout()
        titles.setSpacing(SPACE.xs)
        self.title = GradientTitle(TEXT["welcome_lead"], TEXT["welcome_rest"])
        self.title.setMinimumWidth(0)
        self.subtitle = label(TEXT["workspace_subtitle"], size=TYPE.caption, role="secondary")
        self.subtitle.setMinimumWidth(0)
        self.subtitle.setWordWrap(True)
        titles.addWidget(self.title)
        titles.addWidget(self.subtitle)
        self._row.addLayout(titles, 1)

        self._inline_status = QHBoxLayout()
        self._inline_status.setContentsMargins(0, 0, 0, 0)
        # Empty until there is news; the viewer and the Ready badge cover the idle state.
        self.status = label("", size=TYPE.caption, role="secondary")
        self.status.setWordWrap(True)
        self._inline_status.addWidget(self.status)
        self._row.addLayout(self._inline_status)
        self.ready_badge = ReadyBadge(TEXT["ready_badge"])
        self._row.addWidget(self.ready_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        self.open_actions = QHBoxLayout()
        self.open_actions.setContentsMargins(0, 0, 0, 0)
        self._row.addLayout(self.open_actions)

        self.session = QWidget()
        session_row = QHBoxLayout(self.session)
        session_row.setContentsMargins(0, 0, 0, 0)
        session_row.setSpacing(SPACE.sm)
        session_icon = label("")
        session_icon.setPixmap(make_icon("monitor", COLORS.text_secondary).pixmap(18, 18))
        session_icon.setFixedSize(18, 18)
        session_row.addWidget(session_icon)
        session_row.addWidget(label(TEXT["local_session"], size=TYPE.caption, role="secondary"))
        self._row.addWidget(self.session)

        self.reduced_motion = QCheckBox(TEXT["reduced_motion"])
        self.reduced_motion.setToolTip(TEXT["motion_help"])
        self.reduced_motion.setAccessibleDescription(TEXT["motion_help"])
        self.reduced_motion.setMinimumHeight(LAYOUT.control_min_height)
        self.reduced_motion.toggled.connect(clock.set_reduced)
        clock.reduced_changed.connect(self.reduced_motion.setChecked)
        self._row.addWidget(self.reduced_motion)
        self.help_button = QToolButton()
        self.help_button.setProperty("control", "viewer")
        self.help_button.setIcon(make_icon("keyboard"))
        self.help_button.setMinimumSize(LAYOUT.tool_min_size, LAYOUT.tool_min_size)
        self.help_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.help_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.help_button.setAccessibleName(TEXT["keyboard_help"])
        self.help_button.setToolTip(TEXT["keyboard_help"])
        self.help_button.clicked.connect(self.help_requested)
        self._row.addWidget(self.help_button)
        self._outer.addLayout(self._row)

        self._warning_area = QWidget()
        self._warning_layout = QHBoxLayout(self._warning_area)
        self._warning_layout.setContentsMargins(0, 0, 0, 0)
        self._outer.addWidget(self._warning_area)
        self._warning_area.hide()
        self._apply_density()

    def set_compact(self, compact: bool, show_warning: bool = False) -> None:
        self._compact = bool(compact)
        self._show_warning = bool(show_warning)
        self._apply_density()

    def _apply_density(self) -> None:
        dense = self._compact or self.width() < LAYOUT.compact_breakpoint - LAYOUT.compact_navigation_width
        roomy = not dense and self.width() >= (
            LAYOUT.default_window_width - LAYOUT.compact_navigation_width - SPACE.xxl
        )
        key = (dense, roomy, self._show_warning, bool(self.status.text()))
        if self._density_key == key:
            return
        self._density_key = key
        gutter = LAYOUT.compact_page_gutter if dense else LAYOUT.page_gutter
        vertical = SPACE.sm if dense else LAYOUT.header_padding
        self._outer.setContentsMargins(gutter, vertical, gutter, vertical)
        self._row.setSpacing(SPACE.sm if dense else SPACE.lg)
        self.brand_name.set_dense(dense)
        self.title.set_dense(dense)
        self.subtitle.setVisible(roomy)
        self.session.setVisible(roomy)
        self.ready_badge.setVisible(roomy)

        self._inline_status.removeWidget(self.status)
        self._warning_layout.removeWidget(self.status)
        target = self._warning_layout if self._show_warning else self._inline_status
        target.addWidget(self.status)
        self._warning_area.setVisible(self._show_warning)
        self.status.setMinimumWidth(0 if self._show_warning else SPACE.xxl * 4)
        self.status.setMaximumWidth(16777215 if self._show_warning else SPACE.xxl * 6)
        role = "error" if self._show_warning else "secondary"
        if self.status.property("role") != role:
            self.status.setProperty("role", role)
            self.status.style().unpolish(self.status)
            self.status.style().polish(self.status)
        self.status.setVisible(bool(self.status.text()) and (self._show_warning or roomy))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_warning_layout"):
            self._apply_density()


class MainWindow(QMainWindow):
    def __init__(self, modules: ModuleAvailability | None = None):
        super().__init__()
        self._focus_reveal_pending = False
        self.modules = inspect_modules() if modules is None else modules
        self.setWindowTitle(TEXT["app_title"])
        self.setWindowIcon(make_icon("brand", COLORS.blue))
        self.setMinimumSize(LAYOUT.minimum_window_width, LAYOUT.minimum_window_height)
        self.resize(LAYOUT.default_window_width, LAYOUT.default_window_height)
        self.clock = MotionClock(self)
        self.geometry_cache = FingerprintGeometry()
        root = QWidget()
        root.setObjectName("ApplicationRoot")
        row = QHBoxLayout(root)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        rail_space = QWidget()
        rail_space.setFixedWidth(LAYOUT.compact_navigation_width)
        row.addWidget(rail_space)
        self.navigation = NavigationRail(self.clock, self.geometry_cache)
        self.navigation.setParent(root)
        body = QVBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.header = WorkspaceHeader(self.clock, self.geometry_cache)
        self.header.help_requested.connect(self._show_shortcuts)
        body.addWidget(self.header)
        self.background = AnimatedBackground(self.clock, self.geometry_cache)
        background_layout = QVBoxLayout(self.background)
        background_layout.setContentsMargins(0, 0, 0, 0)
        self.pages = QStackedWidget()
        background_layout.addWidget(self.pages)
        body.addWidget(self.background, 1)
        row.addLayout(body, 1)
        self.command_center = CommandCenter(self.clock, self.geometry_cache, self.modules)
        self.workspace_scroll = self._scroll(self.command_center)
        self.page_registry = {"workspace": self.workspace_scroll}
        self.pages.addWidget(self.workspace_scroll)
        self.quality_page = QualityPage()
        self.command_center.analysis_changed.connect(self.quality_page.set_result)
        self.quality_page.workspace_requested.connect(lambda: self._select_page("workspace"))
        self.restoration_page = RestorationPage()
        self.command_center.analysis_changed.connect(self.restoration_page.set_result)
        self.restoration_page.workspace_requested.connect(self._focus_restoration_controls)
        self.restoration_page.export_requested.connect(self.command_center.export_pdf)
        self.matching_page = MatchingPage()
        self.command_center.analysis_changed.connect(self.matching_page.set_result)
        self.matching_page.workspace_requested.connect(lambda: self._select_page("workspace"))
        # Matching reads the workspace's minutiae, so it needs the extractor too.
        self.matching_connected = (self.command_center.features_connected
                                   and self.modules.matching == Availability.AVAILABLE)
        self.quality_page.matching_available = self.matching_connected
        for key in ("settings", "about"):
            page = QWidget()
            column = QVBoxLayout(page)
            column.setContentsMargins(26, 26, 26, 26)
            card = Card()
            content = QVBoxLayout(card)
            content.setContentsMargins(26, 24, 26, 26)
            content.setSpacing(18)
            content.addWidget(label(TEXT[key], size=23, bold=True))
            description = label(TEXT["settings_description" if key == "settings" else "about_description"], role="secondary")
            description.setWordWrap(True)
            content.addWidget(description)
            if key == "settings":
                self.settings_motion = QCheckBox(TEXT["reduced_motion"])
                self.settings_motion.setAccessibleDescription(TEXT["motion_help"])
                self.settings_motion.setToolTip(TEXT["motion_help"])
                self.settings_motion.setMinimumHeight(LAYOUT.control_min_height)
                self.settings_motion.toggled.connect(self.clock.set_reduced)
                self.clock.reduced_changed.connect(self.settings_motion.setChecked)
                content.addWidget(self.settings_motion)
                content.addWidget(label(TEXT["motion_help"], role="secondary"))
                content.addWidget(label(TEXT["session_only"], size=12, role="secondary"))
            else:
                detail = label(TEXT["about_matching_ready" if self.matching_connected else "about_detail"],
                               role="secondary")
                detail.setWordWrap(True)
                content.addWidget(detail)
                content.addWidget(label(TEXT["module_status"], size=16, bold=True))
                modules_grid = QGridLayout()
                modules_grid.setHorizontalSpacing(32)
                modules_grid.setVerticalSpacing(12)
                for index, module_key in enumerate(("restoration", "quality", "classification", "features", "matching")):
                    available = getattr(self.modules, module_key) == Availability.AVAILABLE
                    modules_grid.addWidget(label(TEXT[module_key]), index, 0)
                    modules_grid.addWidget(label(TEXT["module_available" if available else "module_missing"],
                                                 role="secondary"), index, 1)
                modules_grid.setColumnStretch(2, 1)
                content.addLayout(modules_grid)
                classification_note = label(TEXT["classification_requirements"], role="secondary")
                classification_note.setWordWrap(True)
                content.addWidget(classification_note)
                integrity = label(TEXT["integrity"], role="secondary")
                integrity.setWordWrap(True)
                content.addWidget(integrity)
            column.addWidget(card)
            column.addStretch()
            wrapper = self._scroll(page)
            self.page_registry[key] = wrapper
            self.pages.addWidget(wrapper)
        self.navigation.page_requested.connect(self._select_page)
        # Sections unlock only when the workspace has a working backend binding.
        if self.command_center.restoration_connected:
            self.navigation.set_section_available("restoration", TEXT["nav_restoration_page"])
            self.page_registry["restoration"] = self._scroll(self.restoration_page)
            self.pages.addWidget(self.page_registry["restoration"])
            if self.modules.quality == Availability.AVAILABLE:
                self.navigation.set_section_available("quality", TEXT["nav_quality_page"])
                self.page_registry["quality"] = self._scroll(self.quality_page)
                self.pages.addWidget(self.page_registry["quality"])
            if self.matching_connected:
                self.navigation.set_section_available("matching", TEXT["nav_matching_page"])
                self.page_registry["matching"] = self._scroll(self.matching_page)
                self.pages.addWidget(self.page_registry["matching"])
        self.setCentralWidget(root)
        application = QApplication.instance()
        if application is not None:
            application.installEventFilter(self)
        self.navigation.setFixedHeight(root.height())
        self.navigation.raise_()
        panel = self.command_center.viewport_panel
        panel.set_open_action_host(self.header.open_actions, self._open_image)
        panel.load_button.setProperty("primary", False)
        panel.load_button.setProperty("control", "header-open")
        panel.load_button.setIcon(make_icon("folder", COLORS.text))
        panel.load_button.style().unpolish(panel.load_button)
        panel.load_button.style().polish(panel.load_button)
        open_width = QFontMetrics(font(TYPE.body, bold=True)).horizontalAdvance(TEXT["loading"])
        panel.load_button.setMinimumWidth(open_width + SPACE.xxl + SPACE.xl)
        QWidget.setTabOrder(self.navigation.hub, panel.load_button)
        QWidget.setTabOrder(panel.load_button, self.header.reduced_motion)
        QWidget.setTabOrder(self.header.reduced_motion, self.header.help_button)
        panel.loading_changed.connect(self._loading_status)
        panel.load_finished.connect(self._preview_status)
        self.open_shortcut = QShortcut(QKeySequence(QKeySequence.StandardKey.Open), self)
        self.open_shortcut.activated.connect(self._open_image)
        self.focus_shortcut = QShortcut(QKeySequence("Ctrl+Shift+F"), self)
        self.focus_shortcut.activated.connect(self._toggle_focus_mode)
        self.exit_focus_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self.exit_focus_shortcut.activated.connect(self._exit_focus_mode)
        self.exit_focus_shortcut.setEnabled(self.command_center.focus_mode)
        self.command_center.focus_mode_changed.connect(self.exit_focus_shortcut.setEnabled)
        if self.modules.diagnostics:
            self.header.status.setText(TEXT["module_warning"])
        self._apply_responsiveness()

    def _open_image(self) -> None:
        panel = self.command_center.viewport_panel
        if panel.load_button.isEnabled():
            self._select_page("workspace")
            self.navigation.set_expanded(False)
            panel.choose_image()

    def _toggle_focus_mode(self) -> None:
        self._select_page("workspace")
        self.navigation.set_expanded(False)
        self.command_center.set_focus_mode(not self.command_center.focus_mode)

    def _exit_focus_mode(self) -> None:
        if self.navigation.is_expanded:
            self.navigation.set_expanded(False)
        else:
            self.command_center.set_focus_mode(False)

    def _show_shortcuts(self) -> None:
        dialog = QMessageBox(self)
        dialog.setWindowTitle(TEXT["keyboard_help"])
        dialog.setText(TEXT["keyboard_title"])
        dialog.setInformativeText(TEXT["keyboard_detail"])
        dialog.setStandardButtons(QMessageBox.StandardButton.Close)
        dialog.button(QMessageBox.StandardButton.Close).setText(TEXT["close"])
        dialog.exec()

    def _loading_status(self, busy: bool) -> None:
        if busy and not self.modules.diagnostics:
            self.header.status.setText(TEXT["loading"])
            self.header.set_compact(self.width() < LAYOUT.compact_breakpoint)

    def _preview_status(self, success: bool) -> None:
        if not self.modules.diagnostics:
            self.header.status.setText(TEXT["preview_ready" if success else "load_failed"])
            self.header.set_compact(self.width() < LAYOUT.compact_breakpoint, not success)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.centralWidget() and event.type() == QEvent.Type.Resize:
            self.navigation.setFixedHeight(watched.height())
            self.navigation.move(0, 0)
            self.navigation.raise_()
        elif (event.type() == QEvent.Type.FocusIn and isinstance(watched, QWidget)
              and watched.window() is self and event.reason() in (
                  Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason,
                  Qt.FocusReason.ShortcutFocusReason, Qt.FocusReason.OtherFocusReason)):
            self._reveal_focused_control(watched)
        return super().eventFilter(watched, event)

    def _reveal_focused_control(self, focused: QWidget) -> None:
        for scroll in self.page_registry.values():
            content = scroll.widget()
            if scroll.isVisible() and content is not None and content.isAncestorOf(focused):
                scroll.ensureWidgetVisible(focused, SPACE.md, SPACE.md)
                break

    def _queue_focus_reveal(self) -> None:
        if self._focus_reveal_pending:
            return
        self._focus_reveal_pending = True
        QTimer.singleShot(0, self, self._reveal_retained_focus)

    def _reveal_retained_focus(self) -> None:
        self._focus_reveal_pending = False
        focused = QApplication.focusWidget()
        if (self.isVisible() and not self.isMinimized() and isinstance(focused, QWidget)
                and focused.window() is self and focused.isVisible()):
            self._reveal_focused_control(focused)

    @staticmethod
    def _scroll(widget: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(widget)
        return scroll

    def _focus_restoration_controls(self) -> None:
        """Open the workspace and move to the first usable restoration control."""
        self._select_page("workspace")
        page = self.command_center
        target = page.controls.restore_button
        if not target.isEnabled():
            target = page.controls.mask_button if page.controls.mask_button.isEnabled() else page.controls.damage
        if page.focus_mode:
            page.set_focus_mode(False)
        self.workspace_scroll.ensureWidgetVisible(target)
        if target.focusPolicy() != Qt.FocusPolicy.NoFocus:
            target.setFocus(Qt.FocusReason.OtherFocusReason)

    def _select_page(self, key: str) -> None:
        if key in self.page_registry:
            self.pages.setCurrentWidget(self.page_registry[key])
            self.navigation.set_active_page(key)
            self.header.title.setText(TEXT[key])
            self.header.subtitle.setText(TEXT[{"workspace": "workspace_subtitle", "settings": "settings_description",
                                               "about": "about_description", "quality": "quality_subtitle",
                                               "matching": "matching_subtitle",
                                               "restoration": "restoration_subtitle"}[key]])

    def _apply_responsiveness(self) -> None:
        compact = self.width() < LAYOUT.compact_breakpoint
        self.navigation.set_compact(compact)
        self.command_center.set_compact(compact)
        self.command_center.inspector.set_dense(self.height() < 830)
        self.command_center.refresh_layout()
        show_warning = bool(self.modules.diagnostics) or self.header.status.text() == TEXT["load_failed"]
        self.header.set_compact(compact, show_warning)
        self.command_center.set_tab_order(self.header.help_button)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "command_center"):
            self._apply_responsiveness()
            self._queue_focus_reveal()

    def showEvent(self, event):
        super().showEvent(event)
        self.clock.set_active(not self.isMinimized())

    def hideEvent(self, event):
        self.clock.set_active(False)
        super().hideEvent(event)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and hasattr(self, "clock"):
            self.clock.set_active(self.isVisible() and not self.isMinimized())

    def closeEvent(self, event):
        self.clock.set_active(False)
        super().closeEvent(event)
