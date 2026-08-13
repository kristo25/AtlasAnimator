"""BatchProcessor covers: a good file, a bad file, and default output-path
collision avoidance -- all without needing Qt."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from atlas_animator.core.batch_processor import BatchProcessor, default_output_path


def _make_atlas(path: Path, cols=8, rows=2, cell=64):
    # 8 columns rather than a bare minimum: periodicity detection is
    # statistical and needs a handful of repeats to confirm the true grid
    # confidently, especially once per-frame jitter (below) is added to
    # keep frames from being byte-identical. See the note on the same
    # tradeoff in tests/test_grid_detector.py.
    img = Image.new("RGBA", (cell * cols, cell * rows), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    i = 0
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cell, r * cell
            draw.ellipse(
                [x0 + 4 + i % 3, y0 + 4, x0 + cell - 4 + i % 3, y0 + cell - 4],
                fill=(200, 60, 60, 255),
            )
            i += 1
    img.save(path)


def test_batch_mixed_success_and_failure(tmp_path: Path):
    good = tmp_path / "good.png"
    _make_atlas(good)

    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")

    results = BatchProcessor.run([good, bad], fps=15)
    assert len(results) == 2

    good_result = results[0]
    assert good_result.success
    assert good_result.output_path == tmp_path / "good.gif"
    assert good_result.output_path.exists()
    assert good_result.frame_count == 16

    bad_result = results[1]
    assert not bad_result.success
    assert bad_result.output_path is None
    assert "corrupted" in bad_result.error or "Unable" in bad_result.error


def test_default_output_path_avoids_collisions(tmp_path: Path):
    source = tmp_path / "atlas.png"
    _make_atlas(source)

    first = default_output_path(source)
    assert first == tmp_path / "atlas.gif"
    first.touch()  # simulate it already existing

    second = default_output_path(source)
    assert second == tmp_path / "atlas (1).gif"


def test_batch_progress_callbacks_fire(tmp_path: Path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    _make_atlas(a)
    _make_atlas(b)

    starts = []
    exports = []
    BatchProcessor.run(
        [a, b],
        fps=10,
        on_file_start=lambda i, total, name: starts.append((i, total, name)),
        on_export_progress=lambda i, total, frame, frame_total: exports.append((i, total, frame, frame_total)),
    )
    assert starts == [(1, 2, "a.png"), (2, 2, "b.png")]
    assert exports[-1] == (2, 2, 16, 16)
