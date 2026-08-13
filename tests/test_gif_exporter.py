"""Round-trip tests for GifExporter: exported frame count, size, and timing
must match what was asked for, and export must never touch the source
atlas image (spec section 10)."""
from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

from atlas_animator.core.frame_detector import FrameDetector
from atlas_animator.core.gif_exporter import GifExporter


def _make_atlas(path: Path, cols=4, rows=2, cell=40):
    img = Image.new("RGBA", (cell * cols, cell * rows), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cell, r * cell
            draw.ellipse([x0 + 4, y0 + 4, x0 + cell - 4, y0 + cell - 4], fill=(200, 60, 60, 255))
    img.save(path)
    return img


def test_export_round_trip(tmp_path: Path):
    atlas_path = tmp_path / "atlas.png"
    original_bytes = None
    _make_atlas(atlas_path, cols=4, rows=2, cell=40)
    original_bytes = atlas_path.read_bytes()

    atlas, analysis = FrameDetector.analyze_path(atlas_path)
    assert analysis.frame_count == 8

    out_path = tmp_path / "out.gif"
    GifExporter.export(atlas.image, analysis, out_path, fps=20)

    gif = Image.open(out_path)
    assert gif.n_frames == 8
    assert gif.size == (analysis.frame_width, analysis.frame_height)
    assert gif.info.get("duration") == 50  # 1000/20
    assert gif.info.get("loop") == 0

    # source atlas file on disk must be untouched
    assert atlas_path.read_bytes() == original_bytes


def test_export_respects_removed_frames(tmp_path: Path):
    atlas_path = tmp_path / "atlas.png"
    _make_atlas(atlas_path, cols=3, rows=1, cell=32)
    atlas, analysis = FrameDetector.analyze_path(atlas_path)
    assert analysis.frame_count == 3

    kept = [f for f in analysis.enabled_frames if f.index != 1]
    out_path = tmp_path / "out.gif"
    GifExporter.export(atlas.image, analysis, out_path, fps=12, frame_order=kept)

    gif = Image.open(out_path)
    assert gif.n_frames == 2
