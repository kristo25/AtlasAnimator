"""PreviewView: real-time animation preview (spec section 12).

Wraps the framework-agnostic AnimationController with a QTimer so playback
state stays unit-testable independent of Qt (see core/animation_controller.py).
"""
from __future__ import annotations

from PIL import Image
from PySide6.QtCore import QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import QVBoxLayout, QWidget

from ..core.animation_controller import AnimationController
from .qt_image import pil_to_pixmap

CHECKER_SIZE = 12
CHECKER_LIGHT = QColor(64, 64, 64)
CHECKER_DARK = QColor(48, 48, 48)


class _Canvas(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(240, 240)
        self._pixmap: QPixmap | None = None

    def set_pixmap(self, pixmap: QPixmap | None) -> None:
        self._pixmap = pixmap
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(24, 24, 24))
        self._paint_checkerboard(painter)
        if self._pixmap is not None and not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)

    def _paint_checkerboard(self, painter: QPainter) -> None:
        rect = self.rect()
        y = rect.top()
        row = 0
        while y < rect.bottom():
            x = rect.left()
            col = 0
            while x < rect.right():
                color = CHECKER_LIGHT if (row + col) % 2 == 0 else CHECKER_DARK
                painter.fillRect(QRect(x, y, CHECKER_SIZE, CHECKER_SIZE), color)
                x += CHECKER_SIZE
                col += 1
            y += CHECKER_SIZE
            row += 1


class PreviewView(QWidget):
    frame_changed = Signal(int)
    play_state_changed = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._canvas = _Canvas(self)
        layout.addWidget(self._canvas)

        self._controller = AnimationController()
        self._controller.on_frame_changed = self._handle_frame_changed
        self._controller.on_play_state_changed = self.play_state_changed.emit

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._controller.tick)

        self._pixmaps: list[QPixmap] = []

    @property
    def controller(self) -> AnimationController:
        return self._controller

    def set_frames(self, images: list[Image.Image]) -> None:
        self._pixmaps = [pil_to_pixmap(img) for img in images]
        self._controller.set_frame_count(len(self._pixmaps))
        self._render_current()

    def clear(self) -> None:
        self._pixmaps = []
        self._controller.set_frame_count(0)
        self._timer.stop()
        self._canvas.set_pixmap(None)

    def set_fps(self, fps: int) -> None:
        self._controller.set_fps(fps)
        if self._controller.is_playing:
            self._timer.start(max(1, round(self._controller.frame_duration_ms)))

    def play(self) -> None:
        if not self._pixmaps:
            return
        self._controller.play()
        self._timer.start(max(1, round(self._controller.frame_duration_ms)))

    def pause(self) -> None:
        self._controller.pause()
        self._timer.stop()

    def _handle_frame_changed(self, index: int) -> None:
        self._render_current()
        self.frame_changed.emit(index)

    def _render_current(self) -> None:
        if not self._pixmaps:
            self._canvas.set_pixmap(None)
            return
        index = min(self._controller.current_index, len(self._pixmaps) - 1)
        self._canvas.set_pixmap(self._pixmaps[index])
