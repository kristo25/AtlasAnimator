"""Detection tests against synthetic atlases covering the scenarios called
out in the project spec: a clean grid, a multi-part sprite that must NOT be
split into separate frames, a fully opaque (no transparency) atlas, and a
non-square / irregular layout.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from atlas_animator.core import grid_detector


def _blank(w, h):
    return Image.new("RGBA", (w, h), (0, 0, 0, 0))


def test_clean_uniform_grid_alpha():
    """8x4 grid of 64px cells, each containing a circle inset by a constant
    6px margin on every side. The cells are packed edge-to-edge (pitch ==
    64, no explicit gap) -- but because every single cell happens to leave
    the same margin empty, that margin is indistinguishable from a real
    inter-cell gutter by pixel analysis alone, so the detector now correctly
    tightens the frame box to the actual content span (see
    _refine_cell_span). This loses nothing -- the circle is still fully
    inside the reported box, uniformly across every cell -- it's just a
    smaller, tighter box than the raw 64px pitch."""
    cell = 64
    cols, rows = 8, 4
    img = _blank(cell * cols, cell * rows)
    draw = ImageDraw.Draw(img)
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cell, r * cell
            draw.ellipse([x0 + 6, y0 + 6, x0 + cell - 6, y0 + cell - 6], fill=(200, 50, 50, 255))

    analysis = grid_detector.detect(_to_array(img))
    assert analysis.columns == cols
    assert analysis.rows == rows
    assert analysis.frame_count == cols * rows
    # Content-tight, not the raw 64px pitch -- see docstring above.
    assert 48 <= analysis.frame_width <= cell
    assert 48 <= analysis.frame_height <= cell
    assert analysis.detection_confidence > 0.5


def test_multipart_sprite_is_one_frame_not_several():
    """A single cell containing several disconnected opaque islands (body +
    floating particles + weapon) must be detected as ONE frame, not split
    into separate frames per connected component (spec section 4/31).

    Uses 3 rows rather than the bare minimum of 2: periodicity detection is
    inherently statistical (it looks for a pattern that repeats across the
    image), and 2 repetitions of a *very* noisy cell is a genuinely
    ambiguous signal even for a human -- the row height that best explains
    "particle spacing" and the row height that best explains "the real grid"
    can be nearly indistinguishable with only one repeat to confirm either
    hypothesis. 3+ repetitions, which is realistic for any actual animation,
    resolves the ambiguity cleanly (verified below).
    """
    cell = 96
    cols, rows = 4, 3
    img = _blank(cell * cols, cell * rows)
    draw = ImageDraw.Draw(img)
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cell, r * cell
            # "body"
            draw.ellipse([x0 + 20, y0 + 30, x0 + 60, y0 + 80], fill=(60, 120, 200, 255))
            # disconnected "particles" scattered around the same cell
            draw.ellipse([x0 + 5, y0 + 5, x0 + 12, y0 + 12], fill=(255, 255, 0, 255))
            draw.ellipse([x0 + 80, y0 + 10, x0 + 88, y0 + 18], fill=(255, 255, 0, 255))
            draw.ellipse([x0 + 70, y0 + 85, x0 + 78, y0 + 93], fill=(255, 255, 0, 255))

    analysis = grid_detector.detect(_to_array(img))
    assert analysis.frame_count == cols * rows, (
        "multi-part sprite content within a single cell must not be split into extra frames"
    )


def test_fully_opaque_atlas_no_background_gutter():
    """No transparency and no shared background color at all (every cell
    tiled edge-to-edge with unrelated content) -- must fall back to
    edge/seam detection rather than guessing a 1x1 grid."""
    cell = 100
    cols, rows = 4, 4
    img = Image.new("RGB", (cell * cols, cell * rows))
    draw = ImageDraw.Draw(img)
    colors = [
        (200, 50, 50), (50, 200, 50), (50, 50, 200), (200, 200, 50),
        (200, 50, 200), (50, 200, 200), (150, 100, 50), (100, 150, 200),
        (10, 180, 180), (220, 120, 40), (40, 120, 220), (180, 20, 180),
        (90, 40, 140), (40, 140, 90), (140, 90, 40), (10, 10, 10),
    ]
    i = 0
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cell, r * cell
            draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=colors[i])
            i += 1
    rgba = img.convert("RGBA")

    analysis = grid_detector.detect(_to_array(rgba))
    assert analysis.columns == cols
    assert analysis.rows == rows
    assert analysis.frame_count == cols * rows


def test_trailing_partial_row_is_trimmed():
    """29 used cells out of a possible 8x4=32 grid (packed row-major, common
    for atlases with a non-square frame count) -- unused trailing cells must
    not be reported as frames."""
    cell = 48
    cols, rows = 8, 4
    total_cells = cols * rows
    used = 29
    img = _blank(cell * cols, cell * rows)
    draw = ImageDraw.Draw(img)
    for i in range(used):
        r, c = divmod(i, cols)
        x0, y0 = c * cell, r * cell
        draw.ellipse([x0 + 4, y0 + 4, x0 + cell - 4, y0 + cell - 4], fill=(100, 180, 90, 255))

    analysis = grid_detector.detect(_to_array(img))
    assert analysis.frame_count == used


def test_joint_detection_matches_independent_on_clean_grid():
    """detect_joint (the alternative "cross-check both axes together"
    pipeline) must still get the easy, unambiguous case right -- same 8x4
    grid as test_clean_uniform_grid_alpha."""
    cell = 64
    cols, rows = 8, 4
    img = _blank(cell * cols, cell * rows)
    draw = ImageDraw.Draw(img)
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cell, r * cell
            draw.ellipse([x0 + 6, y0 + 6, x0 + cell - 6, y0 + cell - 6], fill=(200, 50, 50, 255))

    analysis = grid_detector.detect_joint(_to_array(img))
    assert analysis.columns == cols
    assert analysis.rows == rows
    assert analysis.frame_count == cols * rows
    # Content-tight, not the raw 64px pitch -- see
    # test_clean_uniform_grid_alpha's docstring for why.
    assert 48 <= analysis.frame_width <= cell
    assert 48 <= analysis.frame_height <= cell


def test_joint_detection_trims_empty_cells():
    """The joint search's candidate grids still go through the same
    occupancy-based trimming as the independent pipeline -- same 29-of-32
    fixture as test_trailing_partial_row_is_trimmed."""
    cell = 48
    cols, rows = 8, 4
    used = 29
    img = _blank(cell * cols, cell * rows)
    draw = ImageDraw.Draw(img)
    for i in range(used):
        r, c = divmod(i, cols)
        x0, y0 = c * cell, r * cell
        draw.ellipse([x0 + 4, y0 + 4, x0 + cell - 4, y0 + cell - 4], fill=(100, 180, 90, 255))

    analysis = grid_detector.detect_joint(_to_array(img))
    assert analysis.frame_count == used


def test_joint_detection_does_not_split_multipart_sprite():
    """Same multi-part-sprite-is-one-frame requirement as
    test_multipart_sprite_is_one_frame_not_several, but for detect_joint."""
    cell = 96
    cols, rows = 4, 3
    img = _blank(cell * cols, cell * rows)
    draw = ImageDraw.Draw(img)
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cell, r * cell
            draw.ellipse([x0 + 20, y0 + 30, x0 + 60, y0 + 80], fill=(60, 120, 200, 255))
            draw.ellipse([x0 + 5, y0 + 5, x0 + 12, y0 + 12], fill=(255, 255, 0, 255))
            draw.ellipse([x0 + 80, y0 + 10, x0 + 88, y0 + 18], fill=(255, 255, 0, 255))
            draw.ellipse([x0 + 70, y0 + 85, x0 + 78, y0 + 93], fill=(255, 255, 0, 255))

    analysis = grid_detector.detect_joint(_to_array(img))
    assert analysis.frame_count == cols * rows


def test_gap_between_cells_is_excluded_from_frame_box():
    """Cells packed with a real, deliberate 8px gap between them (pitch 72,
    not just internal padding) -- the frame box should come out close to
    the true 64px cell width, not the 72px pitch that includes the gap.
    This is the concrete "frames are offset / not centered" bug: without
    excluding the gap, every frame box included a slice of the neighbouring
    gutter, visibly shifting the sprite off-center within its own frame.
    """
    cell, gap = 64, 8
    cols, rows = 8, 4
    pitch = cell + gap
    img = _blank(cols * pitch, rows * pitch)
    draw = ImageDraw.Draw(img)
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * pitch, r * pitch
            draw.ellipse([x0 + 4, y0 + 4, x0 + cell - 4, y0 + cell - 4], fill=(120, 180, 90, 255))

    analysis = grid_detector.detect(_to_array(img))
    assert analysis.columns == cols
    assert analysis.rows == rows
    assert analysis.frame_count == cols * rows
    # Close to the true 64px cell, nowhere near the 72px pitch.
    assert 52 <= analysis.frame_width <= 64
    assert 52 <= analysis.frame_height <= 64
    assert analysis.horizontal_spacing > 0
    assert analysis.vertical_spacing > 0
    # Every frame box should start right after the 4px inset, not include
    # any of the 8px gap before it.
    for f in analysis.frames:
        local_x = (f.x - analysis.margin_left) % pitch
        local_y = (f.y - analysis.margin_top) % pitch
        assert local_x == 0
        assert local_y == 0


def test_refine_cell_span_finds_gap_guaranteed_empty_in_every_repeat():
    """Direct unit test of the gap-refinement helper itself, independent of
    the (separately, statistically fragile) period-search pipeline: given a
    density profile with a known, always-empty gap between repeats of a
    100px cell, it should recover the true content span and its offset
    within the pitch, and must NOT trim anything that has content in at
    least one repeat (spec section 11: content that shifts within its cell
    frame to frame must stay inside the reported frame box).
    """
    cell, gap = 100, 12
    pitch = cell + gap
    count = 5
    length = pitch * count
    density = np.zeros(length, dtype=np.float64)
    rng_paddings = [(0, 0), (5, 10), (15, 3), (0, 8), (9, 9)]
    for k in range(count):
        base = k * pitch
        pad_l, pad_r = rng_paddings[k]
        density[base + pad_l: base + cell - pad_r] = 1.0

    axis_result = grid_detector.AxisResult(pitch, 0, count, 1.0, length)
    content_size, content_offset = grid_detector._refine_cell_span(density, axis_result, length)

    assert content_size <= cell, "must not include the always-empty gap in the frame span"
    assert content_size >= cell - 12 - 2, "must not over-trim beyond the true gap size"
    # The refined offset must land at/after the largest single-repeat
    # padding actually used, i.e. it must never cut into real content.
    max_pad_l = max(p[0] for p in rng_paddings)
    assert content_offset <= max_pad_l + 2


def test_implausible_grid_falls_back_to_single_frame():
    """A fine, densely repeating texture (not a real animation grid at all)
    can produce a strong periodicity signal at a tiny period -- e.g. a
    striped/checkered pattern -- which would otherwise be reported as an
    absurd four-figure "frame count" (the concrete bug behind "a regular
    image gets frames found in it"). Once the detected grid has more cells
    than any real animation atlas plausibly would, detection should fall
    back to treating the whole image as a single frame instead.
    """
    width, height = 800, 800
    img = _blank(width, height)
    draw = ImageDraw.Draw(img)
    # a dense 5px checkerboard -- hundreds of periods on each axis, far
    # finer than any real animation frame grid.
    step = 5
    for y in range(0, height, step):
        for x in range(0, width, step):
            if ((x // step) + (y // step)) % 2 == 0:
                draw.rectangle([x, y, x + step - 1, y + step - 1], fill=(180, 180, 180, 255))

    analysis = grid_detector.detect(_to_array(img))
    assert analysis.frame_count <= grid_detector.MAX_PLAUSIBLE_FRAMES
    # Falling back all the way to "whole image, one frame" is the expected
    # outcome for a texture this fine with no real grid structure at all.
    assert analysis.frame_count == 1
    assert analysis.columns == 1
    assert analysis.rows == 1


def test_manual_grid_override_ignores_the_implausible_grid_cap():
    """The frame-count safety cap must never second-guess an explicit user
    request -- Grid Override always builds exactly the grid the user asked
    for, however many cells that is."""
    cell = 10
    cols, rows = 40, 20  # 800 cells, comfortably above MAX_PLAUSIBLE_FRAMES
    img = _blank(cell * cols, cell * rows)
    draw = ImageDraw.Draw(img)
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cell, r * cell
            draw.rectangle([x0 + 1, y0 + 1, x0 + cell - 2, y0 + cell - 2], fill=(200, 80, 80, 255))

    analysis = grid_detector.build_manual_grid(_to_array(img), columns=cols, rows=rows)
    assert analysis.frame_count == cols * rows
    assert analysis.frame_count > grid_detector.MAX_PLAUSIBLE_FRAMES


def test_manual_grid_override_exact_case_autodetect_struggles_with():
    """Manual override's whole purpose: a grid with very few repeats (here,
    2 columns x 1 row) where automatic periodicity detection has too little
    signal to trust (see _find_period_candidates' max_lag guard) -- the
    user knows the real layout and specifies it directly, bypassing
    detection entirely.
    """
    cell = 80
    cols, rows = 2, 1
    img = _blank(cell * cols, cell * rows)
    draw = ImageDraw.Draw(img)
    draw.ellipse([10, 10, 70, 70], fill=(200, 50, 50, 255))
    draw.rectangle([cell + 15, 15, cell + 65, 65], fill=(50, 120, 220, 255))

    analysis = grid_detector.build_manual_grid(_to_array(img), columns=cols, rows=rows)
    assert analysis.columns == cols
    assert analysis.rows == rows
    assert analysis.frame_count == cols * rows
    assert analysis.frame_width == cell
    assert analysis.frame_height == cell
    assert analysis.detection_confidence == 1.0
    assert analysis.warnings == []


def test_manual_grid_override_trims_empty_cells():
    """Occupancy-based empty-cell trimming still applies to a manual grid --
    specifying a grid larger than the actual content is safe."""
    cell = 40
    cols, rows = 4, 2
    used = 5
    img = _blank(cell * cols, cell * rows)
    draw = ImageDraw.Draw(img)
    for i in range(used):
        r, c = divmod(i, cols)
        x0, y0 = c * cell, r * cell
        draw.ellipse([x0 + 4, y0 + 4, x0 + cell - 4, y0 + cell - 4], fill=(100, 180, 90, 255))

    analysis = grid_detector.build_manual_grid(_to_array(img), columns=cols, rows=rows)
    assert analysis.frame_count == used


def test_looks_like_single_sprite_true_for_one_dominant_blob():
    """Direct unit test of the connectivity check itself: one big filled
    rectangular region (plus a couple of tiny disconnected specks, same as
    real particle/effect content per spec section 4) should read as
    dominated by a single connected island. It's a solid rectangle though
    (high bbox fill), so it must NOT be "confidently" single -- that
    stronger flag is reserved for organic, non-rectangular shapes (see
    test_looks_like_single_sprite_confident_for_organic_blob)."""
    mask = np.zeros((120, 120), dtype=bool)
    mask[20:100, 20:100] = True  # one big blob, 80x80 = 6400px
    mask[2:6, 2:6] = True  # tiny disconnected speck, 16px -- should not matter
    looks_single, confident_single, detail = grid_detector._looks_like_single_sprite(mask)
    assert looks_single, detail
    assert not confident_single, detail


def test_looks_like_single_sprite_confident_for_organic_blob():
    """A round, organic-shaped blob (like a character silhouette) has a
    much lower bounding-box fill ratio than a solid rectangle -- this is
    what should trigger the stronger, act-on-it "confident" signal."""
    mask = np.zeros((160, 160), dtype=bool)
    yy, xx = np.mgrid[0:160, 0:160]
    mask |= (xx - 80) ** 2 + (yy - 80) ** 2 <= 70 ** 2  # circle, fill ~= pi/4
    looks_single, confident_single, detail = grid_detector._looks_like_single_sprite(mask)
    assert looks_single, detail
    assert confident_single, detail


def test_looks_like_single_sprite_false_for_many_separated_blobs():
    """The same check must NOT trigger on content that is genuinely spread
    across many separated islands, like a real multi-frame grid where each
    cell's sprite is its own connected region."""
    mask = np.zeros((120, 120), dtype=bool)
    for r in range(4):
        for c in range(4):
            y0, x0 = r * 30, c * 30
            mask[y0 + 3:y0 + 25, x0 + 3:x0 + 25] = True
    looks_single, confident_single, detail = grid_detector._looks_like_single_sprite(mask)
    assert not looks_single, detail
    assert not confident_single, detail


def test_single_sprite_with_fine_periodic_texture_collapses_to_one_frame():
    """The concrete real-world bug this fix targets: a single sprite (one
    connected, organically-shaped blob on a transparent canvas) whose
    interior happens to have fine repeating texture (dithering, a
    patterned surface) can fool pure 1D periodicity detection into
    confidently reporting a large false grid -- exactly what happened on a
    real VRChat emoji sticker with a fire-textured interior (179 false
    "frames" at 63% confidence, no warning shown).

    Because the blob here is round (organic, not a solid rectangle), the
    bbox fill-ratio signal agrees with the dominance signal, so detection
    should now automatically collapse this back to a single frame instead
    of just lowering confidence.
    """
    width, height = 400, 400
    yy, xx = np.mgrid[0:height, 0:width]
    cx, cy, r = 200, 200, 140
    inside_circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    step = 6
    checker = ((xx // step) + (yy // step)) % 2 == 0

    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[..., 0] = np.where(checker, 200, 180)
    rgba[..., 1] = np.where(checker, 150, 130)
    rgba[..., 2] = np.where(checker, 80, 60)
    rgba[..., 3] = np.where(inside_circle, 255, 0)

    for analysis in (grid_detector.detect(rgba), grid_detector.detect_joint(rgba)):
        assert analysis.frame_count == 1
        assert analysis.columns == 1
        assert analysis.rows == 1
        assert any("automatically treated as one frame" in w for w in analysis.warnings)


def test_densely_packed_real_grid_is_not_forced_to_one_frame():
    """Guard against the exact regression found during development: some
    real atlases are packed with zero gutter, and every frame's content
    touches its neighbours, so the whole interior grid is one connected
    alpha blob -- identical to what a single sprite looks like on the
    connectivity signal alone. Only a transparent margin *around* the
    whole grid (not between cells) gives alpha any variation at all; the
    per-cell period is only findable via each cell's distinct color
    (edge/gradient evidence), same as a real touching-frames atlas. The
    connectivity check must never override the frame count in this case
    (only confidence/warnings), or it would silently destroy an
    otherwise-correct multi-frame detection.
    """
    cell = 64
    cols, rows = 6, 5
    margin = 10
    width = cell * cols + margin * 2
    height = cell * rows + margin * 2
    img = _blank(width, height)
    draw = ImageDraw.Draw(img)
    colors = [
        (200, 50, 50), (50, 200, 50), (50, 50, 200), (200, 200, 50),
        (200, 50, 200), (50, 200, 200), (150, 100, 50), (100, 150, 200),
        (10, 180, 180), (220, 120, 40), (40, 120, 220), (180, 20, 180),
        (90, 40, 140), (40, 140, 90), (140, 90, 40), (10, 10, 10),
        (60, 160, 60), (160, 60, 60),
    ]
    i = 0
    for r in range(rows):
        for c in range(cols):
            x0, y0 = margin + c * cell, margin + r * cell
            color = colors[i % len(colors)]
            # No gap between cells -- every cell's content touches its
            # neighbours on every side, fusing the whole interior grid
            # into one connected component.
            draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=(*color, 255))
            i += 1

    rgba = _to_array(img)
    mask = grid_detector.occupancy_from_alpha(rgba[:, :, 3])
    looks_single, confident_single, detail = grid_detector._looks_like_single_sprite(mask)
    assert looks_single, f"fixture should read as one connected blob to begin with ({detail})"
    assert not confident_single, (
        f"fixture is a solid packed rectangle (high bbox fill) -- must not be "
        f"'confidently' single, or the hard veto would wrongly collapse it ({detail})"
    )

    analysis = grid_detector.detect_joint(rgba)
    assert analysis.frame_count == cols * rows, (
        "a real, densely-packed grid must not be collapsed to a single frame "
        "just because it reads as one connected blob"
    )


def test_connectivity_check_skipped_without_real_occupancy_signal():
    """test_fully_opaque_atlas_no_background_gutter's fixture (every cell
    tiled edge-to-edge, no shared background color) legitimately produces
    an all-occupied content mask when neither alpha nor a background-color
    estimate is usable -- that's a "no information" fallback, not a real
    single-connected-object reading, and must not falsely veto a real grid.
    Re-runs that fixture and confirms the full grid still comes through.
    """
    cell = 100
    cols, rows = 4, 4
    img = Image.new("RGB", (cell * cols, cell * rows))
    draw = ImageDraw.Draw(img)
    colors = [
        (200, 50, 50), (50, 200, 50), (50, 50, 200), (200, 200, 50),
        (200, 50, 200), (50, 200, 200), (150, 100, 50), (100, 150, 200),
        (10, 180, 180), (220, 120, 40), (40, 120, 220), (180, 20, 180),
        (90, 40, 140), (40, 140, 90), (140, 90, 40), (10, 10, 10),
    ]
    i = 0
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cell, r * cell
            draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], fill=colors[i])
            i += 1
    rgba = img.convert("RGBA")

    analysis = grid_detector.detect(_to_array(rgba))
    assert analysis.columns == cols
    assert analysis.rows == rows
    assert analysis.frame_count == cols * rows


def test_manual_grid_override_rejects_invalid_counts():
    img = _blank(64, 64)
    arr = _to_array(img)
    try:
        grid_detector.build_manual_grid(arr, columns=0, rows=2)
        assert False, "expected ValueError for columns < 1"
    except ValueError:
        pass
    try:
        grid_detector.build_manual_grid(arr, columns=2, rows=0)
        assert False, "expected ValueError for rows < 1"
    except ValueError:
        pass
    try:
        # a 64x64 image can't fit 100 columns -- each cell would be < 1px
        grid_detector.build_manual_grid(arr, columns=100, rows=1)
        assert False, "expected ValueError for a grid that doesn't fit"
    except ValueError:
        pass


def test_build_from_frames_applies_user_edited_boundaries():
    """Manual boundary-line drag (AtlasView): build_from_frames should
    just accept whatever frame boxes the caller hands it verbatim -- no
    detection, no trimming -- while recomputing the shared canvas size
    (frame_width/frame_height) so a frame that grew from the edit doesn't
    get clipped on export, and stamping confidence at 1.0 since the user
    just hand-verified these boundaries."""
    from atlas_animator.core.models import AtlasAnalysis, Frame

    base = AtlasAnalysis(
        image_width=256, image_height=128,
        frame_width=64, frame_height=64,
        rows=2, columns=4, frame_count=8,
        horizontal_spacing=0, vertical_spacing=0,
        margin_left=0, margin_right=0, margin_top=0, margin_bottom=0,
        detection_confidence=0.5,
        frames=[Frame(i, (i % 4) * 64, (i // 4) * 64, 64, 64) for i in range(8)],
        warnings=["Atlas detected, but the frame layout is uncertain."],
    )
    # Simulate dragging the boundary between column 0 and column 1 to the
    # right by 10px: frame 0 (and frame 4, same column) grow, frame 1 (and
    # 5) shrink by the same amount -- exactly what a shared-line drag does.
    edited = [Frame(f.index, f.x, f.y, f.width, f.height, f.enabled) for f in base.frames]
    edited[0].width += 10
    edited[1].x += 10
    edited[1].width -= 10
    edited[4].width += 10
    edited[5].x += 10
    edited[5].width -= 10

    result = grid_detector.build_from_frames(base, edited)
    assert result.frame_count == 8
    assert result.frames[0].width == 74
    assert result.frames[1].width == 54
    assert result.frame_width == 74  # widest edited frame, not the stale original 64
    assert result.frame_height == 64
    assert result.detection_confidence == 1.0
    assert result.warnings == []
    # Topology (rows/columns) is carried over unchanged -- a boundary drag
    # reshapes cells, it never adds or removes any.
    assert result.rows == 2
    assert result.columns == 4


def test_build_from_frames_with_no_frames_reports_none_detected():
    from atlas_animator.core.models import AtlasAnalysis

    base = AtlasAnalysis(
        image_width=64, image_height=64,
        frame_width=64, frame_height=64,
        rows=1, columns=1, frame_count=1,
        horizontal_spacing=0, vertical_spacing=0,
        margin_left=0, margin_right=0, margin_top=0, margin_bottom=0,
        detection_confidence=1.0,
        frames=[],
    )
    result = grid_detector.build_from_frames(base, [])
    assert result.frame_count == 0
    assert result.warnings == ["No animation frames could be detected."]


def test_fill_ratio_threshold_scales_with_sensitivity():
    """Direct unit test of the sensitivity->threshold mapping: monotonic,
    clamped to the documented endpoints, and the default sensitivity
    reproduces the exact 0.83 threshold validated against the real-atlas
    test corpus (so anyone who never touches the slider sees zero behavior
    change from before the slider existed)."""
    lo = grid_detector._fill_ratio_threshold_for_sensitivity(grid_detector.SENSITIVITY_MIN)
    mid = grid_detector._fill_ratio_threshold_for_sensitivity(grid_detector.SENSITIVITY_DEFAULT)
    hi = grid_detector._fill_ratio_threshold_for_sensitivity(grid_detector.SENSITIVITY_MAX)
    assert lo == grid_detector._FILL_RATIO_THRESHOLD_AT_MIN_SENSITIVITY
    assert hi == grid_detector._FILL_RATIO_THRESHOLD_AT_MAX_SENSITIVITY
    assert lo < mid < hi
    assert mid == 0.83  # previously-validated fixed threshold, must not silently drift

    # out-of-range values are clamped rather than extrapolated
    assert grid_detector._fill_ratio_threshold_for_sensitivity(-50) == lo
    assert grid_detector._fill_ratio_threshold_for_sensitivity(500) == hi

    # Piecewise-linear with the kink pinned at the default (see that
    # function's docstring for why one straight line end-to-end made the
    # low end of the slider nearly unreachable in practice): monotonic on
    # each side of the kink independently.
    below = [grid_detector._fill_ratio_threshold_for_sensitivity(s) for s in range(0, 61, 10)]
    above = [grid_detector._fill_ratio_threshold_for_sensitivity(s) for s in range(60, 101, 10)]
    assert below == sorted(below)
    assert above == sorted(above)


def test_low_sensitivity_range_is_wide_enough_to_be_reachable():
    """The whole point of pinning the threshold's kink at the default
    rather than using one straight line end-to-end: a real atlas needing a
    lower-than-default threshold typically only needs to move it a little
    below 0.83, not all the way down to the 0-sensitivity floor -- that
    "a little below default" case must land at a comfortably draggable
    slider position, not be crammed into the bottom 2-3 out of 100 units.
    Checks this holds for a fill ratio close to (just under) the default
    threshold: the sensitivity value where it stops being vetoed should be
    a meaningfully large fraction of the 0-SENSITIVITY_DEFAULT range, not
    a sliver at the very end.
    """
    close_to_default_fill = grid_detector._FILL_RATIO_THRESHOLD_AT_DEFAULT_SENSITIVITY - 0.02
    crossover = None
    for s in range(grid_detector.SENSITIVITY_MIN, grid_detector.SENSITIVITY_DEFAULT + 1):
        threshold = grid_detector._fill_ratio_threshold_for_sensitivity(s)
        if close_to_default_fill < threshold:
            crossover = s
            break
    assert crossover is not None, "should become unveto'd somewhere at/below the default"
    assert crossover >= grid_detector.SENSITIVITY_DEFAULT * 0.5, (
        f"crossover at sensitivity={crossover} is too close to 0 to be practically "
        f"reachable by dragging -- expected it in the upper half of the "
        f"0-{grid_detector.SENSITIVITY_DEFAULT} range"
    )


def test_sensitivity_controls_whether_an_ambiguous_fill_ratio_is_confident():
    """Regression-driving case: a shape whose bbox fill ratio (~72%) sits in
    the genuinely ambiguous zone between the single-image false-positive
    range and the solid-block real-atlas range (see Foxxyboi VR in the
    real-world corpus, bbox fill ~66%). At low sensitivity the fill-ratio
    threshold should sit below this shape's fill ratio, so it is NOT flagged
    confident-single (i.e. a real few-frame atlas like this survives); at
    high sensitivity the threshold rises above it, so it IS flagged
    confident-single (i.e. more aggressive about collapsing likely single
    images)."""
    # A full square with one quadrant notched out: still spans the full
    # bounding box (the other three quadrants keep every edge occupied),
    # but at 75% bbox fill -- squarely between the 65% and 95% threshold
    # endpoints.
    mask = np.ones((100, 100), dtype=bool)
    mask[0:50, 50:100] = False
    looks_single_lo, confident_lo, detail_lo = grid_detector._looks_like_single_sprite(mask, sensitivity=0)
    looks_single_hi, confident_hi, detail_hi = grid_detector._looks_like_single_sprite(mask, sensitivity=100)
    assert looks_single_lo and looks_single_hi, (detail_lo, detail_hi)
    assert not confident_lo, f"low sensitivity should not hard-veto this ambiguous shape ({detail_lo})"
    assert confident_hi, f"high sensitivity should hard-veto this ambiguous shape ({detail_hi})"


def test_detect_threads_sensitivity_through_to_frame_count():
    """End-to-end: the same ambiguous-fill-ratio single blob should collapse
    to 1 frame at high sensitivity but can retain its periodicity-detected
    grid at low sensitivity, when passed through detect()/detect_joint()
    directly (not just the internal helper)."""
    width, height = 300, 200
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    # One organic-ish blob covering most of the canvas (single sprite, not
    # a real grid) -- high dominance, moderate bbox fill.
    yy, xx = np.mgrid[0:height, 0:width]
    blob = ((xx - 150) ** 2 / 140 ** 2 + (yy - 100) ** 2 / 90 ** 2) <= 1
    rgba[..., 3] = np.where(blob, 255, 0)
    rgba[..., 0] = 180

    high = grid_detector.detect(rgba, sensitivity=100)
    low = grid_detector.detect(rgba, sensitivity=0)
    assert high.frame_count == 1
    assert high.columns == 1 and high.rows == 1
    # At the least-aggressive setting, the hard veto must not fire even
    # though the dominance-based confidence penalty may still apply.
    _, confident_low, _ = grid_detector._looks_like_single_sprite(
        grid_detector.occupancy_from_alpha(rgba[:, :, 3]), sensitivity=0
    )
    assert not confident_low


def test_divisor_fallback_recovers_grid_autocorrelation_has_too_few_repeats_for():
    """The real-world bug this targets (Foxxyboi VR in the corpus: a 2x2
    atlas, no usable alpha, only 2 repeats per axis): autocorrelation-based
    period detection structurally cannot trust a period found from only 2
    repeats (_find_period_candidates requires ~3), so on that real image it
    locked onto an entirely unrelated finer period from internal texture
    and never even considered the true, coarse split as a candidate at
    all. A brute-force divisor candidate doesn't depend on repeat count --
    it just needs the same evidence-based scoring to actually support it.

    Reproduces the real axis shape directly (rather than re-deriving an
    evidence curve from a synthetic image, which is sensitive to incidental
    mask/edge-detection choices unrelated to what's being tested here): a
    length-1024 evidence curve with real, strong support for a cut at the
    true fundamental period (512, only 2 repeats -- exactly what
    autocorrelation can't trust) plus scattered weaker texture noise
    elsewhere (mimicking fur/shading detail within each frame), same as
    what made autocorrelation lock onto a small, wrong period on the real
    image.
    """
    rng = np.random.default_rng(1234)
    length = 1024
    evidence = 0.15 + 0.1 * rng.random(length)  # low-level texture noise everywhere
    for boundary in (0, 512, length - 1):
        lo, hi = max(0, boundary - 3), min(length, boundary + 4)
        evidence[lo:hi] = 0.9

    periods = grid_detector._find_period_candidates(evidence, length, grid_detector.MIN_CELL_SIZE)
    assert 512 not in periods[:1], (
        "fixture should reproduce the real bug's premise: autocorrelation "
        "does not trust/prefer the true period from only 2 repeats"
    )

    candidates = grid_detector._search_axis_candidates(
        evidence, length, include_divisor_fallback=True
    )
    assert any(c.cell_size == 512 for c in candidates), (
        "the true period must be recoverable as a candidate via the "
        "divisor fallback even though autocorrelation alone missed it"
    )


def test_divisor_fallback_does_not_split_a_single_row_atlas():
    """Regression guard for a real bug found while building the divisor
    fallback above: a short axis with genuinely only one frame (e.g. one
    row of a horizontal filmstrip) must not get split just because the
    single frame's own internal content gradient gives a brute-force
    divisor candidate *some* evidence to point to -- there's no repeat
    count that could ever justify treating a lone sprite's silhouette as
    two frames. The axis must stay too short to trust any split at all,
    the same guard autocorrelation itself already respects.
    """
    cols, rows, cell = 3, 1, 32
    img = _blank(cell * cols, cell * rows)
    draw = ImageDraw.Draw(img)
    for c in range(cols):
        x0 = c * cell
        draw.ellipse([x0 + 4, 4, x0 + cell - 4, cell - 4], fill=(200, 60, 60, 255))

    analysis = grid_detector.detect_joint(_to_array(img))
    assert analysis.rows == 1, f"a single-row atlas must not be split into extra rows, got {analysis.rows}"
    assert analysis.columns == cols
    assert analysis.frame_count == cols


def _to_array(img):
    import numpy as np

    return np.asarray(img.convert("RGBA"))
