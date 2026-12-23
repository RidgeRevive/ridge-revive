"""Explicit Qt application construction and the reliable desktop entry point."""
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from src.app.main_window import MainWindow
from src.app.theme import LAYOUT, apply_theme

INTRO_ENV = "RIDGEREVIVE_INTRO"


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
    # RIDGEREVIVE_INTRO=0 skips the crime-scene opening; it never runs headless.
    if screen is None or application.platformName() == "offscreen" or os.environ.get(INTRO_ENV) == "0":
        window.show()
    else:
        from src.app.widgets.intro import CrimeSceneIntro
        intro = CrimeSceneIntro(window.geometry_cache, on_reveal=window.show,
                                on_finished=window.activateWindow)
        intro.setGeometry(screen.geometry())
        intro.start()
    return application.exec()
