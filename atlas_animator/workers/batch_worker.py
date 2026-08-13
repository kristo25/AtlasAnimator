"""BatchWorker: runs BatchProcessor on a background thread and forwards
progress to the UI as signals."""
from __future__ import annotations

from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from ..core.batch_processor import BatchItemResult, BatchProcessor
from ..core.frame_detector import DEFAULT_SENSITIVITY


class BatchSignals(QObject):
    file_started = Signal(int, int, str)
    export_progress = Signal(int, int, int, int)
    finished = Signal(list)  # list[BatchItemResult]


class BatchWorker(QRunnable):
    def __init__(
        self,
        paths: list[str],
        fps: int,
        sensitivity: int = DEFAULT_SENSITIVITY,
    ):
        super().__init__()
        self.paths = paths
        self.fps = fps
        self.sensitivity = sensitivity
        self.signals = BatchSignals()

    @Slot()
    def run(self) -> None:
        def on_file_start(index: int, total: int, name: str) -> None:
            self.signals.file_started.emit(index, total, name)

        def on_export_progress(index: int, total: int, frame: int, frame_total: int) -> None:
            self.signals.export_progress.emit(index, total, frame, frame_total)

        results: list[BatchItemResult] = BatchProcessor.run(
            self.paths, self.fps, on_file_start, on_export_progress,
            sensitivity=self.sensitivity,
        )
        self.signals.finished.emit(results)
