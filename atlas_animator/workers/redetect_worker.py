"""RedetectWorker: re-runs automatic detection with a different sensitivity
on an atlas that's already loaded in memory (no disk re-read needed), so
dragging the Detection Sensitivity slider re-analyzes instantly instead of
requiring the atlas to be reopened. Mirrors AnalysisSignals' shape so
MainWindow can reuse its existing completion/error handlers."""
from __future__ import annotations

from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from ..core.atlas_loader import LoadedAtlas
from ..core.frame_detector import DEFAULT_SENSITIVITY, FrameDetector


class RedetectSignals(QObject):
    finished = Signal(object, object)  # LoadedAtlas, AtlasAnalysis
    error = Signal(str)


class RedetectWorker(QRunnable):
    def __init__(
        self,
        atlas: LoadedAtlas,
        sensitivity: int = DEFAULT_SENSITIVITY,
    ):
        super().__init__()
        self.atlas = atlas
        self.sensitivity = sensitivity
        self.signals = RedetectSignals()

    @Slot()
    def run(self) -> None:
        try:
            analysis = FrameDetector.analyze_atlas(
                self.atlas, sensitivity=self.sensitivity
            )
        except Exception as exc:  # noqa: BLE001 - keep the UI alive on any surprise error
            self.signals.error.emit(f"Unexpected error while re-analyzing the atlas:\n{exc}")
            return
        self.signals.finished.emit(self.atlas, analysis)
