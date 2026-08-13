"""GridOverrideWorker: runs FrameDetector.build_manual_grid on a background
thread, mirroring AnalysisWorker exactly (same signal shapes) so
MainWindow can reuse its existing _on_analysis_finished/_on_analysis_error
handlers unchanged when the user corrects detection by hand."""
from __future__ import annotations

from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from ..core.atlas_loader import LoadedAtlas
from ..core.frame_detector import FrameDetector


class GridOverrideSignals(QObject):
    finished = Signal(object, object)  # LoadedAtlas, AtlasAnalysis
    error = Signal(str)


class GridOverrideWorker(QRunnable):
    def __init__(self, atlas: LoadedAtlas, columns: int, rows: int):
        super().__init__()
        self.atlas = atlas
        self.columns = columns
        self.rows = rows
        self.signals = GridOverrideSignals()

    @Slot()
    def run(self) -> None:
        try:
            analysis = FrameDetector.build_manual_grid(self.atlas, self.columns, self.rows)
        except ValueError as exc:
            self.signals.error.emit(str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - keep the UI alive on any surprise error
            self.signals.error.emit(f"Unexpected error while applying the manual grid:\n{exc}")
            return
        self.signals.finished.emit(self.atlas, analysis)
