"""Export progress UI + shared message-box helpers (spec sections 19, 24)."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox, QProgressDialog, QWidget


class ExportProgressDialog(QProgressDialog):
    def __init__(self, total_frames: int, parent: QWidget | None = None):
        super().__init__("Exporting GIF...", None, 0, max(1, total_frames), parent)
        self.setWindowTitle("Export GIF")
        self.setWindowModality(Qt.WindowModal)
        self.setMinimumDuration(0)
        self.setAutoClose(False)
        self.setAutoReset(False)
        self.setValue(0)

    def update_progress(self, current: int, total: int) -> None:
        self.setMaximum(max(1, total))
        self.setValue(current)
        self.setLabelText(f"Exporting GIF...\n\nFrame {current} / {total}")


def show_error(parent: QWidget | None, title: str, message: str) -> None:
    QMessageBox.critical(parent, title, message)


def show_warning(parent: QWidget | None, title: str, message: str) -> None:
    QMessageBox.warning(parent, title, message)


def show_info(parent: QWidget | None, title: str, message: str) -> None:
    QMessageBox.information(parent, title, message)
