"""FrameDetector: orchestrates loading + grid detection into one call the
rest of the app (or a background worker) can invoke."""
from __future__ import annotations

import logging
from pathlib import Path

from . import grid_detector
from .atlas_loader import AtlasLoader, LoadedAtlas
from .models import AtlasAnalysis, Frame

logger = logging.getLogger("atlas_animator.frame_detector")

# Two independent automatic-detection pipelines, run every time (time is not
# a factor the user cares about here -- both are fast even on an 8k atlas):
#   "independent" -- picks the single best period per axis (column, row)
#       using autocorrelation, then refines each independently. Correct
#       whenever each axis has a single clear periodic signal.
#   "joint" -- keeps each axis's top few period candidates and scores every
#       (columns, rows) combination together (cell shape, fill ratio,
#       regularity), so a strong signal on one axis can help resolve genuine
#       ambiguity on the other -- something "independent" structurally can't
#       do, since it commits to a per-axis winner before ever looking at the
#       other axis.
#
# Neither strictly dominates the other on every real atlas (see each
# function's docstring), so rather than asking the user to pick one up
# front, FrameDetector.analyze_atlas below runs both and automatically keeps
# whichever result reports the higher detection_confidence -- the user only
# ever sees the best answer either pipeline could produce, with no manual
# method choice required.
DETECTION_METHODS = {
    "independent": grid_detector.detect,
    "joint": grid_detector.detect_joint,
}
# Tie-break when both pipelines land on the exact same confidence score:
# "joint" is the safer default (validated against a real-world reference
# corpus to never score worse than "independent" and to correctly resolve
# several real cases "independent" gets wrong).
_TIE_BREAK_METHOD = "joint"
DEFAULT_SENSITIVITY = grid_detector.SENSITIVITY_DEFAULT
SENSITIVITY_MIN = grid_detector.SENSITIVITY_MIN
SENSITIVITY_MAX = grid_detector.SENSITIVITY_MAX


class FrameDetector:
    @staticmethod
    def analyze_path(
        path: str | Path,
        sensitivity: int = DEFAULT_SENSITIVITY,
    ) -> tuple[LoadedAtlas, AtlasAnalysis]:
        atlas = AtlasLoader.load(path)
        return atlas, FrameDetector.analyze_atlas(atlas, sensitivity=sensitivity)

    @staticmethod
    def analyze_atlas(
        atlas: LoadedAtlas,
        sensitivity: int = DEFAULT_SENSITIVITY,
    ) -> AtlasAnalysis:
        """Run every detection pipeline in DETECTION_METHODS and keep
        whichever result has the highest detection_confidence. See the
        DETECTION_METHODS comment block above for why: neither pipeline
        strictly dominates the other, and with time not being a constraint,
        there's no reason to make the user pick one up front and live with
        whichever failure mode it has -- just run both and keep the best
        answer.
        """
        diagnostics: list[str] = [
            f"Atlas loaded: {atlas.width}x{atlas.height} ({atlas.path.name})",
            f"Detection sensitivity: {sensitivity}",
        ]

        results: list[tuple[str, AtlasAnalysis, list[str]]] = []
        for name, detect_fn in DETECTION_METHODS.items():
            method_diagnostics: list[str] = [f"-- running '{name}' detection --"]
            analysis = detect_fn(atlas.array, diagnostics=method_diagnostics, sensitivity=sensitivity)
            results.append((name, analysis, method_diagnostics))

        def _rank(item: tuple[str, AtlasAnalysis, list[str]]) -> tuple[float, int]:
            name, analysis, _ = item
            return (analysis.detection_confidence, 1 if name == _TIE_BREAK_METHOD else 0)

        best_name, best_analysis, best_diagnostics = max(results, key=_rank)

        summary = ", ".join(
            f"{name}={analysis.detection_confidence:.2f} ({analysis.frame_count}f)"
            for name, analysis, _ in results
        )
        diagnostics.append(f"Detection method comparison: {summary} -- selected '{best_name}'.")
        diagnostics.extend(best_diagnostics)

        best_analysis.diagnostics = diagnostics
        for line in diagnostics:
            logger.info(line)
        return best_analysis

    @staticmethod
    def build_manual_grid(atlas: LoadedAtlas, columns: int, rows: int) -> AtlasAnalysis:
        """Escape hatch for when automatic detection gets the layout wrong:
        build the frame grid directly from a user-specified column/row
        count instead of running periodicity detection."""
        diagnostics: list[str] = [
            f"Atlas loaded: {atlas.width}x{atlas.height} ({atlas.path.name})"
        ]
        analysis = grid_detector.build_manual_grid(
            atlas.array, columns, rows, diagnostics=diagnostics
        )
        for line in diagnostics:
            logger.info(line)
        return analysis

    @staticmethod
    def apply_manual_frames(base_analysis: AtlasAnalysis, frames: list[Frame]) -> AtlasAnalysis:
        """Escape hatch for a finer-grained correction than build_manual_grid:
        the user dragged one or more detected grid boundary lines in the
        atlas preview (AtlasView), reshaping specific frames without
        changing the overall column/row count. Pure geometry, no detection
        involved -- the caller has already computed the new frame
        boundaries (see AtlasView._commit_line_drag)."""
        diagnostics: list[str] = []
        analysis = grid_detector.build_from_frames(base_analysis, frames, diagnostics=diagnostics)
        for line in diagnostics:
            logger.info(line)
        return analysis
