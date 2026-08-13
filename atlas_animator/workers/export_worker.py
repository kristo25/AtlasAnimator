"""ExportWorker: runs GifExporter on a background thread and reports
progress back to the UI (spec section 19)."""
from __future__ import annotations

from typing import Sequence

from PIL import Image
from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from ..core.gif_exporter import GifExportError, GifExporter
from ..core.models import AtlasAnalysis, Frame


class ExportSignals(QObject):
    progress = Signal(int, int)
    finished = Signal(str)
    error = Signal(str)


class ExportWorker(QRunnable):
    def __init__(
        self,
        atlas_image: Image.Image,
        analysis: AtlasAnalysis,
        output_path: str,
        fps: int,
        frame_order: Sequence[Frame],
    ):
        super().__init__()
        self.atlas_image = atlas_image
        self.analysis = analysis
        self.output_path = output_path
        self.fps = fps
        self.frame_order = list(frame_order)
        self.signals = ExportSignals()

    @Slot()
    def run(self) -> None:
        try:
            def on_progress(current: int, total: int) -> None:
                self.signals.progress.emit(current, total)

            GifExporter.export(
                self.atlas_image,
                self.analysis,
                self.output_path,
                self.fps,
                frame_order=self.frame_order,
                progress_callback=on_progress,
            )
        except GifExportError as exc:
            self.signals.error.emit(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            self.signals.error.emit(str(exc))
            return
        self.signals.finished.emit(str(self.output_path))
