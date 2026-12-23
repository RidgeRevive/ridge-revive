"""Explicit Qt application construction and the reliable desktop entry point."""
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from src.app.main_window import MainWindow
from src.app.theme import LAYOUT, apply_theme


def create_application(argv: list[str] | None = None) -> QApplication:
    """Create or reuse QApplication explicitly; imports never create windows."""
    existing = QApplication.instance()
    if existing is not None:
        return existing
    application = QApplication(sys.argv if argv is None else argv)
    application.setApplicationName("RidgeRevive")
    application.setOrganizationName("RidgeRevive")
    application.styleHints().setColorScheme(Qt.ColorScheme.Light)
    apply_theme(application)
    return application


def main(argv: list[str] | None = None) -> int:
    """Launch the desktop shell; all unimplemented scientific actions stay disabled."""
    application = create_application(argv)
    # The desktop app uses the learned models by default when they are present;
    # RIDGEREVIVE_LEARNED_RESTORATION=0 starts it with the classical filters.
    import os
    from src.restoration.adaptive_restorer import LEARNED_ENV, learned_available, set_learned_enabled
    if LEARNED_ENV not in os.environ:
        set_learned_enabled(learned_available())
    window = MainWindow()
    screen = application.primaryScreen()
    if screen is not None:
        available = screen.availableGeometry()
        window.resize(min(LAYOUT.default_window_width, available.width() - 48),
                      min(LAYOUT.default_window_height, available.height() - 64))
        window.move(available.center() - window.rect().center())
    window.show()
    return application.exec()
