"""Shared light-surface design tokens for Qt and vector painters."""
from dataclasses import dataclass
import os
from pathlib import Path
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication


@dataclass(frozen=True)
class ColorTokens:
    background: str = "#EDF1FF"
    secondary: str = "#DDE8FE"
    lavender: str = "#E9DEFF"
    navy: str = "#142D53"
    accent: str = "#19C4E3"
    blue: str = "#1B60D1"
    on_primary: str = "#FFFFFF"
    violet: str = "#8A53DF"
    success: str = "#24C9A0"
    panel: str = "#FFFFFF"
    text: str = "#162949"
    text_secondary: str = "#4B5E7D"
    muted: str = "#5D6F8D"
    disabled: str = "#5C6D88"
    border: str = "#CED9F1"
    warning: str = "#8A590E"
    error: str = "#B2364A"
    canvas: str = "#F4F8FF"
    primary_hover: str = "#195AC8"
    focus: str = "#174AA4"
    rail_surface: str = "#223F68"
    pressed: str = "#D9E6FE"
    hover_surface: str = "#DCE9FF"
    disabled_surface: str = "#E9EEFA"
    panel_top: str = "#FFFFFF"
    panel_middle: str = "#F5F7FF"
    panel_bottom: str = "#E5EAFD"
    console_bottom: str = "#DEE8FD"
    header_bottom: str = "#DDE8FB"
    surface_border: str = "#BDCEE9"
    light_rim: str = "#FFFFFF"
    shadow: str = "#415F91"
    rail_top: str = "#0C1E44"
    rail_bottom: str = "#1D3F86"
    glow_cyan: str = "#7FE3F7"
    glow_violet: str = "#C9B2FF"


@dataclass(frozen=True)
class TypeTokens:
    small: int = 11
    caption: int = 12
    body: int = 14
    subheading: int = 18
    heading: int = 28
    wordmark: int = 26
    micro: int = 10
    families: tuple[str, ...] = ("Segoe UI", "Segoe UI Variable", "Arial")
    mono_families: tuple[str, ...] = ("Consolas", "Cascadia Code", "Courier New")


@dataclass(frozen=True)
class SpacingTokens:
    xs: int = 4
    sm: int = 8
    md: int = 12
    lg: int = 16
    panel: int = 20
    xl: int = 24
    xxl: int = 32


@dataclass(frozen=True)
class LayoutTokens:
    radius: int = 20
    control_radius: int = 8
    icon_stroke: float = 1.5
    focus_width: int = 2
    console_radius: int = 24
    console_sample_width: int = 86
    console_sample_height: int = 68
    console_compact_sample_height: int = 74
    console_sample_radius: int = 12
    border_width: int = 1
    control_min_height: int = 42
    tool_min_size: int = 36
    scrollbar_width: int = 12
    header_padding: int = 12
    header_radius: int = 18
    page_gutter: int = 24
    compact_page_gutter: int = 16
    workspace_gap: int = 20
    inspector_width: int = 320
    right_column_width: int = 620
    compact_inspector_width: int = 260
    analysis_row_height: int = 66
    compact_analysis_row_height: int = 60
    detail_region_size: int = 32
    detail_view_height: int = 136
    detail_compact_view_height: int = 104
    console_action_width: int = 150
    console_action_height: int = 42
    viewport_min_width: int = 240
    viewport_min_height: int = 170
    compact_viewport_min_height: int = 260
    canvas_radius: int = 14
    viewer_toolbar_radius: int = 26
    viewer_message_lines: int = 1
    compact_viewer_message_lines: int = 2
    navigation_width: int = 320
    compact_navigation_width: int = 104
    rail_margin: int = 12
    rail_radius: int = 26
    gauge_ring_width: int = 7
    gauge_ring_size: int = 58
    navigation_compact_expanded_width: int = 264
    navigation_transition_ms: int = 200
    navigation_spin_ms: int = 220
    navigation_step_degrees: int = 30
    navigation_inner_radius: int = 86
    navigation_ring_width: int = 14
    navigation_segment_gap: float = 2.0
    minimum_window_width: int = 900
    minimum_window_height: int = 480
    default_window_width: int = 1440
    default_window_height: int = 900
    compact_breakpoint: int = 1340


@dataclass(frozen=True)
class DepthTokens:
    inset_x: int = 8
    inset_top: int = 4
    inset_bottom: int = 12
    shadow_spread: int = 8
    shadow_offset_y: int = 4
    shadow_layer_alpha: int = 5
    contact_alpha: int = 18
    inner_rim_inset: float = 1.5
    background_fingerprint_opacity: float = .46
    background_static_opacity: float = .32


COLORS = ColorTokens()
TYPE = TypeTokens()
SPACE = SpacingTokens()
LAYOUT = LayoutTokens()
DEPTH = DepthTokens()


def color(value: str, alpha: int = 255) -> QColor:
    result = QColor(value)
    result.setAlpha(alpha)
    return result


def font(size: int = TYPE.body, *, bold: bool = False, mono: bool = False,
         tracking: float = 0.0) -> QFont:
    result = QFont()
    result.setFamilies(list(TYPE.mono_families if mono else TYPE.families))
    result.setPixelSize(size)
    result.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    result.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, tracking)
    return result


def stylesheet() -> str:
    c = COLORS
    return f"""
    QWidget {{ color: {c.text}; }}
    QMainWindow, QWidget#ApplicationRoot {{ background: {c.background}; }}
    QLabel {{ background: transparent; border: none; }}
    QLabel[role="secondary"] {{ color: {c.text_secondary}; }}
    QLabel[role="muted"] {{ color: {c.muted}; }}
    QLabel[role="error"] {{ color: {c.error}; }}
    QLabel[role="nav"] {{ color: #D3DFF2; }}
    QLabel[role="brand"] {{ color: {c.blue}; }}
    QFrame#Card, QFrame#Header {{ background: transparent; border: none; }}
    QFrame#Divider {{ background: {c.border}; border: none; }}
    QFrame#ModuleNotice {{ background: {c.canvas}; border: 1px solid {c.border};
        border-radius: {LAYOUT.control_radius}px; }}
    QPushButton {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {c.panel_top}, stop:1 {c.secondary}); border: 1px solid {c.surface_border};
        border-radius: {LAYOUT.control_radius}px; padding: 10px {SPACE.lg}px; font-weight: 600; }}
    QPushButton[primary="true"] {{ color: {c.on_primary};
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {c.blue}, stop:1 {c.violet});
        border-color: {c.blue}; }}
    QPushButton:enabled:hover {{ border-color: {c.blue}; background: {c.hover_surface}; }}
    QPushButton[primary="true"]:enabled:hover {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 {c.primary_hover}, stop:1 {c.violet}); }}
    QPushButton:enabled:pressed {{ background: {c.pressed}; }}
    QPushButton[primary="true"]:enabled:pressed {{ background: {c.focus}; }}
    QPushButton:disabled {{ color: {c.disabled}; background: {c.disabled_surface}; border-color: {c.border}; }}
    QPushButton:enabled:focus {{ border: {LAYOUT.focus_width}px solid {c.focus}; padding: 9px {SPACE.lg-1}px; }}
    QPushButton[control="header-open"] {{ color: {c.text};
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {c.panel_top}, stop:1 {c.canvas});
        border-color: {c.focus}; padding: 8px 14px; }}
    QPushButton[control="header-open"]:enabled:hover {{ background: {c.hover_surface}; border-color: {c.blue}; }}
    QPushButton[control="header-open"]:enabled:pressed {{ background: {c.pressed}; }}
    QPushButton[control="header-open"]:enabled:focus {{ border: {LAYOUT.focus_width}px solid {c.focus}; padding: 7px 13px; }}
    QPushButton[control="header-open"]:disabled {{ color: {c.disabled}; background: {c.disabled_surface};
        border-color: {c.border}; }}
    QToolButton[control="viewer"] {{ color: {c.text};
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {c.panel_top}, stop:1 {c.secondary});
        border: 1px solid {c.border}; border-radius: {LAYOUT.control_radius}px; padding: 4px 8px; }}
    QToolButton[control="viewer"]:enabled:hover {{ background: {c.hover_surface}; border-color: {c.blue}; }}
    QToolButton[control="viewer"]:enabled:checked {{ color: {c.blue}; background: {c.secondary}; border-color: {c.blue}; }}
    QToolButton[control="viewer"]:enabled:pressed {{ background: {c.pressed}; border-color: {c.focus}; }}
    QToolButton[control="viewer"]:enabled:focus {{ border: {LAYOUT.focus_width}px solid {c.focus}; padding: 3px 7px; }}
    QToolButton[control="viewer"]:disabled {{ color: {c.disabled}; background: {c.disabled_surface}; border-color: {c.border}; }}
    QComboBox {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {c.panel_top}, stop:1 {c.canvas}); border: 1px solid {c.surface_border}; border-radius: {LAYOUT.control_radius}px;
        min-height: 30px; padding: 2px 10px; }}
    QComboBox:enabled:hover {{ border-color: {c.blue}; }}
    QComboBox:enabled:focus {{ border: {LAYOUT.focus_width}px solid {c.focus}; padding: 1px 9px; }}
    QComboBox:disabled {{ color: {c.disabled}; background: {c.disabled_surface}; border-color: {c.border}; }}
    QComboBox::drop-down {{ border: none; width: 22px; }}
    QComboBox::down-arrow {{ image: none; }}
    QComboBox QAbstractItemView {{ background: {c.panel}; color: {c.text};
        border: 1px solid {c.surface_border}; border-radius: {LAYOUT.control_radius}px;
        padding: 4px; outline: 0; selection-background-color: {c.secondary};
        selection-color: {c.blue}; }}
    QComboBox QAbstractItemView::item {{ min-height: 30px; padding: 4px 10px;
        border-radius: {LAYOUT.control_radius-2}px; color: {c.text}; }}
    QComboBox QAbstractItemView::item:hover {{ background: {c.hover_surface}; color: {c.text}; }}
    QComboBox QAbstractItemView::item:selected {{ background: {c.secondary}; color: {c.blue};
        font-weight: 600; }}
    QComboBox QAbstractItemView QScrollBar:vertical {{ width: 10px; background: {c.canvas};
        border-radius: 5px; margin: 2px; }}
    QComboBox QAbstractItemView QScrollBar::handle:vertical {{ background: {c.surface_border};
        min-height: 26px; border: none; border-radius: 5px; }}
    QComboBox QAbstractItemView QScrollBar::handle:vertical:hover {{ background: {c.blue}; }}
    QComboBox QAbstractItemView QScrollBar::add-line:vertical,
    QComboBox QAbstractItemView QScrollBar::sub-line:vertical {{ height: 0; }}
    QComboBox QAbstractItemView QScrollBar::add-page:vertical,
    QComboBox QAbstractItemView QScrollBar::sub-page:vertical {{ background: transparent; }}
    QCheckBox {{ spacing: 7px; background: transparent;
        border: {LAYOUT.focus_width}px solid transparent; border-radius: {LAYOUT.control_radius}px; }}
    QCheckBox::indicator {{ width: 17px; height: 17px; }}
    QCheckBox:enabled:focus {{ color: {c.focus}; border-color: {c.focus}; }}
    QProgressBar {{ background: {c.secondary}; border: none; border-radius: 2px; }}
    QProgressBar::chunk {{ background: {c.blue}; border-radius: 2px; }}
    QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
    QScrollBar:vertical {{ width: {LAYOUT.scrollbar_width}px; background: {c.secondary};
        border-radius: {LAYOUT.control_radius-2}px; }}
    QScrollBar::handle:vertical {{ background: {c.text_secondary}; min-height: 40px;
        border: 2px solid {c.secondary}; border-radius: {LAYOUT.control_radius-2}px; }}
    QScrollBar::handle:vertical:hover {{ background: {c.blue}; }}
    QScrollBar::handle:vertical:pressed {{ background: {c.focus}; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
    QToolTip {{ background: {c.navy}; color: white; padding: 8px; border: none; }}
    QListView, QAbstractItemView {{ background: {c.panel}; color: {c.text}; outline: 0;
        selection-background-color: {c.secondary}; selection-color: {c.blue}; }}
    """


def apply_theme(application: QApplication) -> None:
    # The Windows offscreen backend can have an empty font database.
    if not QFontDatabase.families():
        system_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        for name in ("segoeui.ttf", "segoeuib.ttf", "consola.ttf", "consolab.ttf"):
            path = system_fonts / name
            if path.is_file():
                QFontDatabase.addApplicationFont(str(path))
    application.setStyle("Fusion")
    application.setFont(font())
    palette = QPalette()
    for role, value in (
        (QPalette.ColorRole.Window, COLORS.background),
        (QPalette.ColorRole.WindowText, COLORS.text),
        (QPalette.ColorRole.Base, COLORS.panel),
        (QPalette.ColorRole.Text, COLORS.text),
        (QPalette.ColorRole.Button, COLORS.secondary),
        (QPalette.ColorRole.ButtonText, COLORS.text),
        (QPalette.ColorRole.Highlight, COLORS.blue),
        (QPalette.ColorRole.HighlightedText, COLORS.panel),
    ):
        palette.setColor(role, color(value))
    application.setPalette(palette)
    application.setStyleSheet(stylesheet())
