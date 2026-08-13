"""BatchProcessor: run detection + GIF export across multiple atlas files
in one pass.

Each GIF is written next to its source atlas by default -- the whole point
of batch mode is converting a folder of atlases without being prompted for
a save location N times. Framework-agnostic (no Qt) so it's directly
testable; workers/batch_worker.py is the thin Qt wrapper that runs this on
a background thread and forwards progress as signals.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .frame_detector import DEFAULT_SENSITIVITY, FrameDetector
from .gif_exporter import GifExportError, GifExporter

# (file_index, total_files, filename)
FileStartCallback = Callable[[int, int, str], None]
# (file_index, total_files, current_frame, total_frames)
ExportProgressCallback = Callable[[int, int, int, int], None]


@dataclass
class BatchItemResult:
    source_path: Path
    output_path: Path | None
    frame_count: int
    confidence: float
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None


def default_output_path(source_path: Path) -> Path:
    """Where a GIF for this atlas is saved by default: right next to it,
    same name. If that name is already taken, append a numeric suffix
    rather than silently overwriting an existing file.
    """
    candidate = source_path.with_suffix(".gif")
    if not candidate.exists():
        return candidate
    parent, stem = source_path.parent, source_path.stem
    i = 1
    while True:
        candidate = parent / f"{stem} ({i}).gif"
        if not candidate.exists():
            return candidate
        i += 1


class BatchProcessor:
    @staticmethod
    def run(
        paths: list[str | Path],
        fps: int,
        on_file_start: FileStartCallback | None = None,
        on_export_progress: ExportProgressCallback | None = None,
        sensitivity: int = DEFAULT_SENSITIVITY,
    ) -> list[BatchItemResult]:
        results: list[BatchItemResult] = []
        total = len(paths)

        for index, raw_path in enumerate(paths):
            source_path = Path(raw_path)
            if on_file_start:
                on_file_start(index + 1, total, source_path.name)

            try:
                atlas, analysis = FrameDetector.analyze_path(
                    source_path, sensitivity=sensitivity
                )
            except Exception as exc:  # noqa: BLE001 - one bad file (corrupt/unreadable/etc) must not abort the batch
                results.append(
                    BatchItemResult(source_path, None, 0, 0.0, [], error=str(exc))
                )
                continue

            if not analysis.enabled_frames:
                results.append(
                    BatchItemResult(
                        source_path,
                        None,
                        0,
                        analysis.detection_confidence,
                        analysis.warnings,
                        error="No animation frames could be detected.",
                    )
                )
                continue

            output_path = default_output_path(source_path)

            def progress(current: int, frame_total: int, _index: int = index) -> None:
                if on_export_progress:
                    on_export_progress(_index + 1, total, current, frame_total)

            try:
                GifExporter.export(
                    atlas.image, analysis, output_path, fps, progress_callback=progress
                )
            except GifExportError as exc:
                results.append(
                    BatchItemResult(
                        source_path,
                        None,
                        analysis.frame_count,
                        analysis.detection_confidence,
                        analysis.warnings,
                        error=str(exc),
                    )
                )
                continue

            results.append(
                BatchItemResult(
                    source_path,
                    output_path,
                    analysis.frame_count,
                    analysis.detection_confidence,
                    analysis.warnings,
                    error=None,
                )
            )

        return results
