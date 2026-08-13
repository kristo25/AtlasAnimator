"""AnalysisWorker: runs FrameDetector on a background thread so opening a
large atlas never freezes the UI (spec sections 19 & 23)."""
from __future__ import annotations

from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from ..core.atlas_loader import AtlasLoadError
from ..core.frame_detector import DEFAULT_SENSITIVITY, FrameDetector


class AnalysisSignals(QObject):
    finished = Signal(object, object)  # LoadedAtlas, AtlasAnalysis
    error = Signal(str)


class AnalysisWorker(QRunnable):
    def __init__(
        self,
        path: str,
        sensitivity: int = DEFAULT_SENSITIVITY,
    ):
        super().__init__()
        self.path = path
        self.sensitivity = sensitivity
        self.signals = AnalysisSignals()

    @Slot()
    def run(self) -> None:
        try:
            atlas, analysis = FrameDetector.analyze_path(
                self.path, sensitivity=self.sensitivity
            )
        except AtlasLoadError as exc:
            self.signals.error.emit(str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - keep the UI alive on any surprise error
            self.signals.error.emit(f"Unexpected error while analyzing the atlas:\n{exc}")
            return
        self.signals.finished.emit(atlas, analysis)
