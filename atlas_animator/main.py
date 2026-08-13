"""VRC Atlas Reanimator entry point."""
from __future__ import annotations

import logging
import sys
import traceback

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from . import __version__
from .resources import icon_path
from .ui.main_window import MainWindow

logger = logging.getLogger("atlas_animator")

DARK_STYLESHEET = """
QWidget { background-color: #202020; color: #ddd; }
QPushButton { background-color: #3a3a3a; border: 1px solid #555; border-radius: 4px; padding: 6px 10px; }
QPushButton:hover { background-color: #464646; }
QPushButton:disabled { color: #777; background-color: #2a2a2a; }
QSpinBox {
    background-color: #2a2a2a;
    border: 1px solid #555;
    border-radius: 3px;
    padding: 2px 2px 2px 4px;
    min-height: 20px;
}
QSpinBox::up-button, QSpinBox::down-button {
    subcontrol-origin: border;
    width: 18px;
    height: 11px;
    background-color: #3a3a3a;
    border-left: 1px solid #555;
}
QSpinBox::up-button { subcontrol-position: top right; border-top-right-radius: 3px; }
QSpinBox::down-button { subcontrol-position: bottom right; border-bottom-right-radius: 3px; }
QSpinBox::up-button:hover, QSpinBox::down-button:hover { background-color: #4a4a4a; }
QSpinBox::up-button:pressed, QSpinBox::down-button:pressed { background-color: #555; }
QSpinBox::up-button:disabled, QSpinBox::down-button:disabled { background-color: #2a2a2a; }
/* Once a subcontrol (::up-button/::down-button above) has any box property
   -- background-color, border, etc. -- set via QSS, Qt stops calling the
   style's native arrow-drawing primitive for it and renders a plain empty
   box instead. The arrow itself has to be drawn explicitly via the
   ::up-arrow/::down-arrow subcontrols; a zero-size box with only left/right
   borders transparent and one solid border forms a small triangle, the
   same trick used for CSS-only arrows on the web. */
QSpinBox::up-arrow, QSpinBox::down-arrow { width: 0px; height: 0px; }
QSpinBox::up-arrow {
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-bottom: 5px solid #ddd;
}
QSpinBox::down-arrow {
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid #ddd;
}
QSpinBox::up-arrow:disabled { border-bottom-color: #666; }
QSpinBox::down-arrow:disabled { border-top-color: #666; }
QListWidget { background-color: #181818; border: 1px solid #444; }
QSplitter::handle { background-color: #333; }
QMenuBar { background-color: #2a2a2a; }
QMenuBar::item:selected { background-color: #444; }
QMenu { background-color: #2a2a2a; }
QMenu::item:selected { background-color: #444; }
"""


def _install_crash_guard() -> None:
    """Real gotcha with PySide6/PyQt: an unhandled Python exception raised
    inside a Qt slot -- including one invoked asynchronously from a
    QThreadPool worker's finished/error signal, which is how every
    background operation in this app reports back to the UI -- does not
    behave like a normal uncaught exception. Qt's C++ event loop has no way
    to propagate it, and the default behavior is to tear down the whole
    process instead of printing a traceback and continuing. That turns any
    small bug in a signal handler into a full app crash with no error
    message at all.

    Replacing sys.excepthook is the standard fix: it intercepts anything
    that would otherwise reach that default behavior, logs the full
    traceback, and shows a message box so the user sees what happened and
    the app stays open (spec section 24: don't let uncaught exceptions
    crash the app for normal user errors).
    """

    def handle_exception(exc_type, exc_value, exc_traceback) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        text = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
        logger.error("Unhandled exception:\n%s", text)
        try:
            QMessageBox.critical(
                None,
                "Unexpected error",
                "Something went wrong, but VRC Atlas Reanimator will stay open.\n\n"
                f"{exc_value}",
            )
        except Exception:  # noqa: BLE001 - the crash guard itself must never crash
            pass

    sys.excepthook = handle_exception


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    app = QApplication(sys.argv)
    app.setApplicationName("VRC Atlas Reanimator")
    app.setApplicationVersion(__version__)
    app.setStyleSheet(DARK_STYLESHEET)

    icon_file = icon_path()
    if icon_file.exists():
        app.setWindowIcon(QIcon(str(icon_file)))

    _install_crash_guard()

    window = MainWindow()
    window.resize(1360, 860)
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
