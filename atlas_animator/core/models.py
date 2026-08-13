"""Core data structures shared across the detection, extraction, and export
pipeline. Deliberately framework-agnostic (no Qt imports) so this module can
be unit tested and reused headlessly.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Frame:
    """A single detected animation frame, in original-atlas pixel space."""

    index: int
    x: int
    y: int
    width: int
    height: int
    enabled: bool = True

    @property
    def box(self) -> tuple[int, int, int, int]:
        """Return (left, top, right, bottom) suitable for PIL crop()."""
        return (self.x, self.y, self.x + self.width, self.y + self.height)


@dataclass
class AtlasAnalysis:
    """Result of running FrameDetector over an atlas image."""

    image_width: int
    image_height: int

    frame_width: int
    frame_height: int

    rows: int
    columns: int

    frame_count: int

    horizontal_spacing: int
    vertical_spacing: int

    margin_left: int
    margin_right: int
    margin_top: int
    margin_bottom: int

    detection_confidence: float  # 0.0 - 1.0

    frames: list[Frame] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    # Free-form diagnostic strings collected during detection (section 32).
    diagnostics: list[str] = field(default_factory=list)

    @property
    def enabled_frames(self) -> list[Frame]:
        return [f for f in self.frames if f.enabled]
