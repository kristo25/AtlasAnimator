"""TimelineWidget: thumbnail strip of detected frames (spec section 14).

Supports click-to-jump, drag-and-drop reordering, and right-click / delete
to remove a frame from the exported animation (spec section 15) without
touching the source atlas.
"""
from __future__ import annotations

from PIL import Image
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QListWidget,
    QListWidgetItem,
    QMenu,
)

from .qt_image import pil_to_pixmap

THUMB_SIZE = 72


class TimelineWidget(QListWidget):
    frame_selected = Signal(int)      # position in the current display order
    frame_removed = Signal(int)       # position in the current display order
    frames_reordered = Signal(list)   # new list of original frame indices

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setViewMode(QListWidget.IconMode)
        self.setFlow(QListWidget.LeftToRight)
        self.setWrapping(False)
        self.setMovement(QListWidget.Snap)
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setIconSize(QSize(THUMB_SIZE, THUMB_SIZE))
        self.setFixedHeight(THUMB_SIZE + 44)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setResizeMode(QListWidget.Adjust)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)
        self.itemClicked.connect(lambda item: self.frame_selected.emit(self.row(item)))
        self.model().rowsMoved.connect(self._on_rows_moved)

        delete_shortcut = QShortcut(QKeySequence(Qt.Key_Delete), self)
        delete_shortcut.activated.connect(self.remove_current)

    # InternalMove drag-drop mode makes this widget accept drops for its own
    # reordering, which would otherwise swallow a dragged-in atlas file
    # before it ever reaches MainWindow's dropEvent (spec section 20: drag
    # and drop should work anywhere on the window, not just the empty-state
    # screen). Ignoring URL drags here lets Qt's normal event propagation
    # forward them up to the parent instead.
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.ignore()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.ignore()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.ignore()
            return
        super().dropEvent(event)

    def set_frames(self, images: list[Image.Image], original_indices: list[int]) -> None:
        self.clear()
        for display_index, (image, original_index) in enumerate(zip(images, original_indices)):
            pixmap = pil_to_pixmap(image).scaled(
                THUMB_SIZE, THUMB_SIZE, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            item = QListWidgetItem(QIcon(pixmap), str(display_index + 1))
            item.setData(Qt.UserRole, original_index)
            item.setTextAlignment(Qt.AlignHCenter)
            self.addItem(item)

    def highlight_index(self, display_index: int) -> None:
        if 0 <= display_index < self.count():
            self.setCurrentRow(display_index)

    def remove_current(self) -> None:
        """Remove whichever frame is currently selected/highlighted --
        shared by the Delete-key shortcut, the right-click menu, and the
        explicit "Remove Selected Frame" button in the main window (spec
        section 15: right-click OR a small delete button, either way this
        only edits the frame list, never the source atlas)."""
        row = self.currentRow()
        if row >= 0:
            self.frame_removed.emit(row)

    def _show_context_menu(self, pos) -> None:
        item = self.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        remove_action = menu.addAction("Remove Frame")
        chosen = menu.exec(self.mapToGlobal(pos))
        if chosen == remove_action:
            self.frame_removed.emit(self.row(item))

    def _on_rows_moved(self, *_args) -> None:
        order = [self.item(i).data(Qt.UserRole) for i in range(self.count())]
        self.frames_reordered.emit(order)
