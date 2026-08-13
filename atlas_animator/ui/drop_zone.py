"""DropZone: the empty-state widget shown before any atlas is loaded, also
reused as the "load a different atlas" screen while one is already open
(spec section 20 + the "load new atlas without restarting" workflow).

Accepts a dragged-in image file (or several at once) or a browse-for-file
click. Selecting/dropping a single file loads it into the normal
interactive workspace; selecting/dropping several triggers batch
conversion (MainWindow decides which based on how many paths come through).
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFileDialog, QLabel, QPushButton, QVBoxLayout, QWidget

from ..core.atlas_loader import SUPPORTED_EXTENSIONS


def build_image_filter() -> str:
    patterns = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_EXTENSIONS))
    return f"Atlas Images ({patterns})"


class DropZone(QWidget):
    files_selected = Signal(list)  # list[str], one or more atlas paths
    back_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setObjectName("DropZone")

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)
        layout.setSpacing(16)

        title = QLabel("Drop Atlas Image Here")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 20px; color: #ccc;")

        subtitle = QLabel("or")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet("color: #888;")

        browse_btn = QPushButton("Browse Image")
        browse_btn.setFixedWidth(180)
        browse_btn.clicked.connect(self._browse)

        hint = QLabel(
            "Supports PNG, JPG, and WEBP atlases of any size or layout.\n"
            "Select or drop more than one to batch-convert them all."
        )
        hint.setAlignment(Qt.AlignCenter)
        hint.setStyleSheet("color: #666; font-size: 11px;")

        # Only shown when this screen was reached via "Load New Atlas" from
        # an already-open animation, so there's a way out that doesn't
        # require picking a file (spec-driven: switching atlases shouldn't
        # feel like it discards your current work with no escape hatch).
        self._back_btn = QPushButton("<- Back to current animation")
        self._back_btn.setFixedWidth(200)
        self._back_btn.clicked.connect(self.back_clicked.emit)
        self._back_btn.hide()

        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(browse_btn, alignment=Qt.AlignCenter)
        layout.addWidget(hint)
        layout.addWidget(self._back_btn, alignment=Qt.AlignCenter)

        self.setStyleSheet(
            "#DropZone { border: 2px dashed #666; border-radius: 10px; }"
        )

    def set_can_go_back(self, can_go_back: bool) -> None:
        self._back_btn.setVisible(can_go_back)

    def _browse(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Open Atlas Image(s)", "", build_image_filter()
        )
        if paths:
            self.files_selected.emit(paths)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.toLocalFile()]
        if paths:
            self.files_selected.emit(paths)
