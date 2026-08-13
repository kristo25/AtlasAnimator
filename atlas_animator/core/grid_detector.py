"""GridDetector: infers the most likely frame grid for an atlas image.

Algorithm summary (see project plan for full rationale):

1. Build an occupancy mask from alpha transparency (if the image actually
   uses transparency) and/or from a detected background color, so the
   detector works for both transparent and opaque atlases (spec sections
   4 and 6).
2. From each mask's column/row density profile, derive two evidence
   signals: how "empty" a position is (rewards wide zero-density gutters)
   and how sharply density changes there (rewards step boundaries between a
   fully used row and a partially used one, e.g. a packed trailing row).
3. Independently compute a raw pixel-gradient "seam" signal, which detects
   frame boundaries even when there is no transparency or background color
   difference at all -- i.e. a densely packed, fully opaque atlas where
   every pixel is "content" (spec section 5/29: don't just guess
   width/columns, actually inspect the image).
4. Merge these into one evidence curve per axis. The true cell period is
   found via the curve's autocorrelation (Wiener-Khinchin, computed with an
   FFT so it stays fast on large atlases): periodic evidence -- e.g. a seam
   recurring every 128px -- produces a strong autocorrelation peak at lag
   128, robustly aggregated over every offset in the image rather than
   trusting just the handful of sample points a single grid guess would
   check (which is noisy for coarse grids with few repeats).
5. Given the fundamental period, refine the exact offset/count with a
   local search, build the frame grid, trim fully-empty trailing rows and
   columns, drop individually empty cells (packed atlases often leave the
   last row partially filled), and compute a confidence score.
6. Also run a 2D connectivity check on the content mask (see
   _looks_like_single_sprite): a real grid's content is *usually* split
   into several separate islands by the gutter between cells, while a
   single sprite/sticker is essentially one connected object no matter how
   periodic its internal texture looks to the (inherently 1D)
   autocorrelation step above. Dominance of one connected island alone
   isn't safe to act on -- some real, very densely packed atlases have
   every frame's content touching its neighbours and read identically to a
   single sprite on that signal alone -- so a second signal, the dominant
   island's own bounding-box fill ratio, decides how far to act on it: a
   real touching-frames atlas is a solid rectangle (high fill), a single
   sprite is an organic silhouette (lower fill). Both signals agreeing
   overrides the frame count outright back to a single frame;
   dominance alone (fill ratio inconclusive) only lowers confidence and
   warns. Combined with a raw cell-count cap (MAX_PLAUSIBLE_FRAMES) for
   the most extreme cases, this is the mitigation for the "a regular,
   non-atlas image gets frames found in it" failure mode.
"""
from __future__ import annotations

import logging

import numpy as np

from .alpha_profile import (
    density_profiles,
    estimate_background_color,
    gradient_energy,
    has_alpha_variation,
    mask_informativeness,
    normalize,
    occupancy_from_alpha,
    occupancy_from_color,
)
from .models import AtlasAnalysis, Frame

logger = logging.getLogger("atlas_animator.grid_detector")

MIN_CELL_SIZE = 8
EMPTY_CELL_OCCUPANCY_THRESHOLD = 0.003  # 0.3% of a cell's pixels must be "content"
LOW_CONFIDENCE_THRESHOLD = 0.6
SHRINKAGE_PSEUDOCOUNT = 4

# A grid this fine is far more likely to be fine repeating texture (fur,
# dithering, a patterned background) mistaken for a frame grid than a real,
# usable animation atlas -- the spec's own examples top out at "hundreds of
# frames" on an 8192x8192 atlas. Autocorrelation-based period detection has
# no built-in sense of what a "plausible" animation frame count looks like,
# so on an image that isn't a grid at all (a single photo/sticker with no
# real frames) it can lock onto fine texture periodicity and confidently
# report thousands of tiny "frames". This is a blunt but effective safety
# net for that specific failure mode: falling back to the whole image as
# one frame is a far less harmful wrong answer than committing to a
# four-figure frame count nobody could actually use.
MAX_PLAUSIBLE_FRAMES = 600

# Below this many total "frames" (moderate false positives -- tens to low
# hundreds), MAX_PLAUSIBLE_FRAMES doesn't help at all, and periodicity alone
# genuinely cannot tell a real grid apart from fine repeating texture (fur,
# a patterned surface) inside a single sprite: both look like a strong,
# clean periodic signal to autocorrelation, which only ever looks at 1D
# density/gradient profiles. The connectivity check below (see
# _looks_like_single_sprite) is a structurally different, 2D signal aimed
# at that gap: a real multi-frame atlas *usually* holds its content in
# several spatially separate islands, split apart by the gutter between
# cells, while one sprite is exactly one dominant island (plus maybe a few
# small disconnected particle/effect bits, spec section 4).
#
# Dominance alone isn't safe to act on though: testing against real atlases
# found some are packed with zero gutter, so every frame's content touches
# its neighbours and the *entire* atlas reads as one 100%-dominant blob too
# -- identical to a single sprite on that signal alone. The fix is a second
# signal on top: the dominant blob's own fill ratio (pixels / bounding-box
# area, see _count_significant_components). A real touching-frames atlas is
# essentially a solid rectangle (high fill, close to 1.0), while a single
# sprite/character is an organic silhouette with real negative space around
# limbs/edges even within its own tight bounding box (noticeably lower
# fill). Only when *both* dominance and low fill agree (SINGLE_SPRITE_
# FILL_RATIO_THRESHOLD) is it safe to override the frame count outright
# (see _cap_implausible_grid / detect_joint's candidate filtering).
# Dominance alone still lowers confidence and warns (SINGLE_SPRITE_
# CONFIDENCE_CAP) even when the fill ratio says "don't override" -- some
# uncertainty is real even for a solid-block atlas that happens to look
# identical to a single sprite on the primary signal.
#
# The fill-ratio cutoff is a genuine precision/recall knob, not a constant
# with one obviously-correct value: a real atlas with very few frames (say
# 4) and noticeably uneven content per frame can land in the same fill-
# ratio range as an organic single-sprite silhouette -- there's no fixed
# threshold that's simultaneously safe for every atlas library. Rather than
# picking one fixed cutoff and living with whichever failure mode it
# doesn't cover, it's exposed as a user-adjustable "Detection Sensitivity"
# (see SENSITIVITY_DEFAULT / _fill_ratio_threshold_for_sensitivity): higher
# sensitivity vetoes more readily (fewer single-image false positives, more
# risk of wrongly collapsing a real few-frame atlas with uneven content);
# lower sensitivity trusts periodicity more (fewer real atlases wrongly
# collapsed, more risk of a single image being reported as multi-frame).
SINGLE_SPRITE_DOMINANCE_THRESHOLD = 0.35
SINGLE_SPRITE_MIN_AREA_FRACTION = 0.0015
SINGLE_SPRITE_MAX_WORKING_DIM = 160
SINGLE_SPRITE_CONFIDENCE_CAP = 0.45

# The connectivity veto above is built on ``content_mask`` -- alpha
# transparency when available, but otherwise a *guessed* single global
# background color (see _build_content_mask). That guess is only reliable
# when the atlas really does have one consistent background -- some real,
# fully-opaque atlases instead give every cell its own distinct background
# (a colored overlay per frame, a busy textured backdrop that isn't a flat
# color at all), which makes the color-estimated mask noisy enough to
# accidentally read as "one big dominant blob" even though the frames are
# genuinely separate and correctly detected. Two real cases from testing
# (VRChat emote atlases with a colored-tint-per-frame background) were
# being wrongly collapsed from 64 real frames down to 1 this way, even
# though periodicity detection had already found the exact right 8x8 grid
# with high confidence on both axes.
#
# ``_axis_candidate_margin`` / ``_axis_leftover`` below give the joint
# search two independent, purely-periodicity-based signals to check before
# ever consulting the connectivity veto: how far the best candidate period
# is ahead of the next-best alternative (an axis that's genuinely
# ambiguous has multiple similarly-scoring candidates; a confidently
# correct one has one clear winner), and how exactly it tiles the image
# (a deliberately designed grid usually divides the atlas evenly or
# nearly so; accidental texture periodicity rarely lines up that cleanly
# with the whole image's dimensions). When BOTH axes clear both bars *and*
# the joint search's own winning combination is each axis's own top
# candidate (not a compromise pick), that's strong enough, independent
# structural evidence to let the grid stand even when the connectivity
# check alone would have vetoed it.
#
# These thresholds were derived empirically against the real corpus (Test
# Ref/single_images -- every one of those genuine single-sprite false-
# positive cases the veto exists to protect against falls clearly short of
# at least one of the two bars, so this rescue path never fires for them;
# see the module's development notes). This only ever *removes* a veto
# that would otherwise fire -- it can never turn a correctly-vetoed single
# sprite into a fabricated grid, since it does nothing when
# confident_single_sprite is already False.
AXIS_MARGIN_OVERRIDE_THRESHOLD = 1.15
AXIS_LEFTOVER_OVERRIDE_MAX = 2  # pixels

# A margin-clearing top candidate (see AXIS_MARGIN_OVERRIDE_THRESHOLD) still
# isn't necessarily trustworthy on its own if it's only confirmed by a
# handful of repeats -- an axis with just 2 repeats has essentially one
# internal boundary to check, so a spurious candidate can easily look
# unambiguous relative to that axis's own (equally weak) alternatives while
# still being flat-out wrong. Real testing found exactly this: injecting a
# 2-repeat axis's own "confident" top pick into the other, genuinely
# well-supported axis (8 repeats) let the weak one hijack the strong one.
# Requiring the donor candidate to be confirmed by several repeats before
# it's allowed to influence the other axis keeps the injection one-
# directional in practice -- a reliable, multi-repeat-confirmed axis
# rescuing a genuinely ambiguous one, never the reverse.
AXIS_DONOR_MIN_REPEATS = 3

SENSITIVITY_MIN = 0
SENSITIVITY_MAX = 100
# Reproduces the fill-ratio cutoff (0.83) validated against a real-world
# corpus before sensitivity became user-adjustable -- the slider's default
# position changes nothing for anyone who never touches it.
SENSITIVITY_DEFAULT = 60
_FILL_RATIO_THRESHOLD_AT_MIN_SENSITIVITY = 0.55
_FILL_RATIO_THRESHOLD_AT_DEFAULT_SENSITIVITY = 0.83
_FILL_RATIO_THRESHOLD_AT_MAX_SENSITIVITY = 0.95


def _fill_ratio_threshold_for_sensitivity(sensitivity: int) -> float:
    """Map a 0-100 "Detection Sensitivity" value to the bbox fill-ratio
    threshold _looks_like_single_sprite uses to decide whether it's
    confident enough to override the frame count outright. See the
    SINGLE_SPRITE_DOMINANCE_THRESHOLD comment block for what moving this
    knob actually trades off.

    Piecewise-linear with the kink pinned exactly at
    (SENSITIVITY_DEFAULT, _FILL_RATIO_THRESHOLD_AT_DEFAULT_SENSITIVITY)
    rather than one straight line from end to end -- a single line was
    tried first and made the low end nearly unreachable in practice: real
    atlases genuinely needing a lower threshold (very few frames, uneven
    per-frame content -- see the module docstring's Foxxyboi VR example)
    typically only need to move the cutoff a little below the default, not
    all the way to _AT_MIN_SENSITIVITY. Under one straight line from a
    high default down to a low minimum, that "a little below default" case
    was crammed into the bottom 2-3 slider units, which is unusable by
    drag and easy to miss even by typing a value. The two-segment version
    spreads the same low endpoint across the *entire* 0-SENSITIVITY_DEFAULT
    half of the slider, so nearby-the-default adjustments actually
    correspond to a proportionate, easily-reachable slider range --
    without changing the default's own threshold at all (it's the pinned
    kink, not interpolated).
    """
    s = max(SENSITIVITY_MIN, min(SENSITIVITY_MAX, sensitivity))
    lo = _FILL_RATIO_THRESHOLD_AT_MIN_SENSITIVITY
    mid = _FILL_RATIO_THRESHOLD_AT_DEFAULT_SENSITIVITY
    hi = _FILL_RATIO_THRESHOLD_AT_MAX_SENSITIVITY
    if s <= SENSITIVITY_DEFAULT:
        t = s / SENSITIVITY_DEFAULT if SENSITIVITY_DEFAULT else 1.0
        return lo + t * (mid - lo)
    t = (s - SENSITIVITY_DEFAULT) / (SENSITIVITY_MAX - SENSITIVITY_DEFAULT)
    return mid + t * (hi - mid)


class AxisResult:
    """``cell_size`` is the true frame span used for each frame's box, while
    ``pitch`` is the cell-to-cell step (equal to ``cell_size`` unless a
    packing gutter was found by ``_refine_axis_result``, in which case pitch
    is the larger fundamental period and cell_size is the smaller true
    content span within it -- see that function's docstring for why frames
    must not just take the whole pitch as their box (spec section 27 models
    spacing and frame size as separate fields for exactly this reason)."""

    __slots__ = ("cell_size", "offset", "count", "score", "pitch", "leftover_start", "leftover_end")

    def __init__(self, cell_size, offset, count, score, length, pitch=None):
        self.cell_size = cell_size
        self.offset = offset
        self.count = count
        self.score = score
        self.pitch = pitch if pitch is not None else cell_size
        self.leftover_start = offset
        self.leftover_end = length - offset - max(0, count - 1) * self.pitch - cell_size


def _build_axis_evidence(
    masks_with_weight: list[tuple[np.ndarray, float]],
    axis: int,
    edge_energy: np.ndarray,
) -> np.ndarray:
    """Combine density-derived evidence from one or more occupancy masks
    with the raw pixel-gradient seam signal into a single evidence curve.
    """
    total_weight = sum(w for _, w in masks_with_weight)
    density_evidence = None
    if total_weight > 1e-6:
        density_evidence = np.zeros_like(edge_energy, dtype=np.float64)
        for mask, weight in masks_with_weight:
            col_density, row_density = density_profiles(mask)
            density = col_density if axis == 0 else row_density
            zero_evidence = normalize(1.0 - density)
            deriv = np.abs(np.diff(density, prepend=density[0]))
            deriv_evidence = normalize(deriv)
            combined = 0.6 * zero_evidence + 0.4 * deriv_evidence
            density_evidence += (weight / total_weight) * combined

    edge_evidence = normalize(edge_energy)

    if density_evidence is None:
        return edge_evidence
    return 0.55 * density_evidence + 0.45 * edge_evidence


def _highpass(signal: np.ndarray, window: int) -> np.ndarray:
    """Subtract a local moving average to remove smooth, low-frequency
    trends from an evidence curve before autocorrelation.

    Natural image content is spatially smooth, which on its own produces
    strong autocorrelation at *short* lags regardless of any real grid
    structure (nearby columns simply look alike). That smooth bias can
    outscore the true, sharper periodic seam signal. High-pass filtering
    removes the slow trend and leaves the sharp, repeating boundary spikes
    that actually indicate frame edges.
    """
    window = max(3, window | 1)  # force odd
    kernel = np.ones(window) / window
    baseline = np.convolve(signal, kernel, mode="same")
    return signal - baseline


def _autocorrelation(signal: np.ndarray) -> np.ndarray:
    """Normalized autocorrelation of a 1D signal via FFT (fast enough for
    8k-px axes). ``result[h]`` is the correlation at lag ``h``; result[0] == 1.
    """
    n = signal.size
    centered = signal - signal.mean()
    size = 1
    while size < 2 * n:
        size *= 2
    f = np.fft.rfft(centered, n=size)
    acf = np.fft.irfft(f * np.conjugate(f), n=size)[:n].real
    denom = acf[0] if acf[0] > 1e-9 else 1.0
    return acf / denom


def _find_period_candidates(evidence: np.ndarray, length: int, min_cell: int) -> list[int]:
    """Return candidate fundamental periods, strongest first, derived from
    local maxima of the evidence curve's autocorrelation.

    The global autocorrelation maximum is normally the right answer -- it is
    aggregated over every overlapping offset in the signal, so it is far
    less sensitive to noise than scoring a handful of sample points. The one
    failure mode worth guarding against is locking onto a harmonic of the
    true period (e.g. picking 256 when the real cell width is 128). We
    correct for that by preferring a *smaller* peak only when it evenly
    divides the best peak (within a small tolerance) and is nearly as
    strong -- an unrelated small-lag peak (texture noise, not a harmonic)
    won't qualify, so it can't hijack the result.
    """
    max_lag = length // 2
    # Autocorrelation needs a few repeated periods to be statistically
    # meaningful. An axis too short to fit at least ~3 cells at the minimum
    # cell size doesn't have enough signal to trust -- guessing here tends
    # to lock onto noise rather than a real grid, so it's safer to fall
    # back to treating the whole axis as one cell.
    if max_lag < min_cell * 3:
        return []

    window = max(9, (length // 64))
    filtered = _highpass(evidence, window)
    acf = _autocorrelation(filtered)
    acf = acf[: max_lag + 1]

    local_maxima = []
    for h in range(min_cell, max_lag):
        if acf[h] > acf[h - 1] and acf[h] >= acf[h + 1] and acf[h] > 0.08:
            local_maxima.append((h, float(acf[h])))

    if not local_maxima:
        return []

    local_maxima.sort(key=lambda c: -c[1])
    best_h, best_score = local_maxima[0]

    chosen = best_h
    for h, s in local_maxima:
        if h >= chosen or s < best_score * 0.75:
            continue
        remainder = chosen % h
        tol = max(1.0, h * 0.08)
        if remainder <= tol or (h - remainder) <= tol:
            chosen = h

    ordered = [chosen] + [h for h, _ in local_maxima if h != chosen]
    return ordered


def _shrunk_score(evidence: np.ndarray, positions: np.ndarray) -> float:
    """Mean evidence at the given boundary positions, shrunk toward the
    signal's global mean so that candidates supported by only one or two
    sample points can't out-score a candidate confirmed at many points just
    because they got lucky.
    """
    global_mean = float(evidence.mean())
    if positions.size == 0:
        return global_mean
    vals = evidence[positions]
    k = SHRINKAGE_PSEUDOCOUNT
    return float((vals.sum() + k * global_mean) / (vals.size + k))


def _evaluate_period(evidence: np.ndarray, length: int, h: int) -> tuple[int, int, float]:
    """For a fixed cell size ``h``, find the best offset and cell count.

    Always prefers the offset that fits the *most* cells into the axis
    (score is only used to break ties among offsets that achieve that same
    max count). Scoring boundary evidence directly is unreliable for this
    decision: a real, symmetric gutter is a *flat* plateau of low content
    density, so its exact center (offset 0, i.e. no cells sacrificed) often
    scores no higher -- sometimes lower -- on sharp edge/derivative signals
    than an offset shifted to land on a content edge instead. Letting score
    override frame count risks silently losing a real trailing frame.
    Genuinely empty cells (e.g. an atlas with fewer frames than its grid has
    cells) are handled separately, downstream, by occupancy-based trimming
    once the frame rectangles exist -- so being generous with cell count
    here is always safe.
    """
    offset_step = max(1, h // 32)
    results: list[tuple[int, int, float]] = []
    for off in range(0, h, offset_step):
        n = (length - off) // h
        if n < 1:
            continue
        positions = np.array([off + h * k for k in range(0, n + 1)])
        positions = positions[(positions > 0) & (positions < length)]
        score = _shrunk_score(evidence, positions)
        results.append((off, n, score))

    if not results:
        return 0, max(1, length // h), 0.0

    max_n = max(r[1] for r in results)
    best_at_max_n = max((r for r in results if r[1] == max_n), key=lambda r: r[2])
    return best_at_max_n


DIVISOR_FALLBACK_MAX_K = 8

# How much better a divisor candidate's evidence score has to be than an
# existing (autocorrelation-derived) candidate before it's allowed to rank
# ahead of it -- a plain ">" was tried first and is too sensitive: on a
# real, correctly-detected grid, autocorrelation's harmonic-corrected pick
# can still score a few percent below some unrelated divisor value purely
# from sampling noise (see _search_axis_candidates' docstring), which would
# wrongly bump it down. The true fix case this feature targets (an atlas
# with too few repeats for autocorrelation to ever propose the right period
# at all) clears this margin with room to spare -- roughly 50-60% higher,
# not a few percent -- so a substantial margin filters out the noisy
# near-ties while still letting a genuinely well-supported divisor
# candidate through.
DIVISOR_OVERRIDE_MARGIN = 1.5


def _divisor_fallback_periods(length: int, min_cell: int) -> list[int]:
    """A small set of "just divide the axis evenly into k pieces" candidate
    cell sizes, for k = 2..DIVISOR_FALLBACK_MAX_K.

    Autocorrelation-based period detection (_find_period_candidates) needs
    several repeats to trust its own peak-picking -- an axis with only 2 or
    3 real frames legitimately can't provide that, so it isn't just
    "uncertain" about the true period, it can fail to ever consider it as a
    candidate at all, and lock onto a completely unrelated finer period
    instead (fur texture, dithering, a patterned surface -- exactly the
    same kind of signal SINGLE_SPRITE_* guards against elsewhere, just
    winning outright here instead of getting flagged). These divisor
    candidates don't depend on repeat count at all, so they always cover
    the "very few frames" case. They aren't used unconditionally, though:
    each one is scored with the exact same evidence-based _evaluate_period
    function as autocorrelation-derived candidates, so a divisor only wins
    a spot when the evidence genuinely supports a real content/color
    boundary at that cut -- not just because it exists as a hypothesis.
    """
    out = []
    for k in range(2, DIVISOR_FALLBACK_MAX_K + 1):
        h = length // k
        if h < min_cell:
            break
        out.append(h)
    return out


def _search_axis_candidates(
    evidence: np.ndarray,
    length: int,
    min_cell: int = MIN_CELL_SIZE,
    top_k: int = 3,
    include_divisor_fallback: bool = False,
) -> list[AxisResult]:
    """Like ``_search_axis``, but returns up to ``top_k`` candidate
    AxisResults (best first) instead of committing to a single winner --
    used by the joint two-axis grid search (``detect_joint``), which needs
    more than one option per axis to cross-check against the other axis.

    ``include_divisor_fallback`` inserts up to ``top_k`` more candidates
    from ``_divisor_fallback_periods`` (see its docstring) into the pool,
    each placed by evidence score relative to the *existing* candidates --
    ahead of any autocorrelation candidate it clearly outscores, behind any
    it doesn't. A flat "always lower rank" scheme was tried first and
    doesn't work: on a real few-repeat atlas, the period autocorrelation
    happened to prefer (from a weak, unreliable signal) can score barely
    above the "treat it as one frame" floor, while a divisor candidate the
    evidence actually supports scores 50%+ higher -- if the autocorrelation
    candidate keeps first claim on rank 0 regardless, the joint search's
    per-candidate rank penalty (JOINT_RANK_PENALTY) alone is enough to keep
    the clearly-better candidate from ever winning.

    Crucially, this *inserts into* the existing autocorrelation order
    rather than re-sorting the whole pool by score -- the two autocorrelation
    candidates' relative order must never change from this step. Trying a
    full score-sort first broke real, previously-correct grids: autocorrelation's
    own top candidate is chosen by _find_period_candidates' harmonic-
    preference logic (favoring the true fundamental period over a multiple
    of it that a raw per-candidate score can, on its own, occasionally
    prefer) -- re-sorting the *autocorrelation* candidates by that same raw
    score right back afterward would silently discard the harmonic
    correction it just made and reopen the exact failure mode it exists to
    avoid. Divisor candidates never went through that correction (there's
    nothing to correct -- they're not derived from a periodicity peak at
    all), so only they are score-placed; the autocorrelation-derived
    entries keep the order that logic already decided.
    """
    periods = _find_period_candidates(evidence, length, min_cell)

    single_score = _shrunk_score(evidence, np.array([], dtype=int))
    fallback = AxisResult(length, 0, 1, single_score * 0.5, length)

    candidates = []
    seen_h: set[int] = set()
    for h in periods[:top_k]:
        seen_h.add(h)
        offset, n, score = _evaluate_period(evidence, length, h)
        if n >= 1 and score > fallback.score:
            candidates.append(AxisResult(h, offset, n, score, length))

    # Same "too short to trust any period" guard _find_period_candidates
    # applies to autocorrelation (an axis needs room for at least ~3 cells
    # at the minimum cell size before any split is statistically
    # meaningful) -- divisor candidates need it too. Without this, a single-
    # cell axis (e.g. one row of a horizontal filmstrip) always "beats" the
    # single-frame fallback by splitting on the *content's own* internal
    # gradient (a sprite's silhouette isn't flat, so there's always some
    # evidence variation to exploit), fabricating a second row that isn't
    # real -- there is no repeat count involved that could ever justify it.
    max_lag = length // 2
    axis_long_enough_to_trust_any_split = max_lag >= min_cell * 3

    if include_divisor_fallback and axis_long_enough_to_trust_any_split:
        for h in _divisor_fallback_periods(length, min_cell):
            if h in seen_h:
                continue
            seen_h.add(h)
            offset, n, score = _evaluate_period(evidence, length, h)
            if n < 1 or score <= fallback.score:
                continue
            divisor_candidate = AxisResult(h, offset, n, score, length)
            insert_at = len(candidates)
            for i, existing in enumerate(candidates):
                if divisor_candidate.score > existing.score * DIVISOR_OVERRIDE_MARGIN:
                    insert_at = i
                    break
            candidates.insert(insert_at, divisor_candidate)

    return candidates[:top_k] or [fallback]


def _axis_candidate_margin(candidates: list["AxisResult"]) -> float:
    """How far the best candidate's score is ahead of the runner-up's, as a
    ratio -- see the AXIS_MARGIN_OVERRIDE_THRESHOLD comment block for what
    this is used for. 0.0 (never "confident") when there's no second
    candidate to compare against, or when the top candidate's own score
    isn't positive -- both cases mean there's nothing to measure a margin
    against, not that the top candidate is unambiguously good.
    """
    if len(candidates) < 2 or candidates[0].score <= 0:
        return 0.0
    return candidates[0].score / max(candidates[1].score, 1e-6)


def _axis_leftover(candidate: "AxisResult", length: int) -> int:
    """Unused pixels after fitting ``candidate`` into an axis of ``length``
    -- 0 means the candidate tiles the axis exactly."""
    return length - candidate.offset - candidate.count * candidate.cell_size


def _inject_cross_axis_candidate(
    candidates: list["AxisResult"],
    other_axis_top: "AxisResult",
    evidence: np.ndarray,
    length: int,
) -> tuple[list["AxisResult"], "AxisResult | None"]:
    """Add the OTHER axis's own top candidate cell size as one more
    hypothesis for THIS axis -- many real atlases use the same (often
    square) cell size on both axes even when this axis's own periodicity
    signal is weaker or more ambiguous than the other axis's (e.g. because
    the sprite's silhouette happens to have an internal symmetry that
    produces a stronger, but spurious, competing period on this axis
    alone). Scored with the exact same _evaluate_period function as every
    other candidate, so it only ever wins a spot in the joint search when
    the evidence genuinely supports a real boundary at that cell size on
    THIS axis too -- not just because the other axis liked it.

    Returns the (possibly unchanged) candidate list plus the injected
    AxisResult itself (or None if nothing was added) -- detect_joint uses
    the latter to give it a favorable rank in the joint search (see
    _candidates_with_rank) despite being appended at the end of the list.
    """
    cell = other_axis_top.cell_size
    if any(c.cell_size == cell for c in candidates):
        return candidates, None  # already present, nothing to add
    offset, count, score = _evaluate_period(evidence, length, cell)
    if count < 1 or score <= 0:
        return candidates, None
    injected = AxisResult(cell, offset, count, score, length)
    return candidates + [injected], injected


def _candidates_with_rank(
    candidates: list["AxisResult"], injected: "AxisResult | None"
) -> list[tuple[int, "AxisResult"]]:
    """Pair each candidate with the rank _joint_grid_score's JOINT_RANK_
    PENALTY should use. Ordinary candidates use their position in the list
    (0 = this axis's own strongest choice per _find_period_candidates'
    harmonic-aware ordering). The injected cross-axis candidate (if any)
    always uses rank 0 instead of its real (otherwise worst-possible) list
    position -- it isn't a weak autocorrelation runner-up that lost out on
    its own axis, it's an independently well-motivated hypothesis (the
    other axis's own top pick), and should compete against this axis's own
    top candidate on that basis rather than being penalized purely for
    having been appended last.
    """
    return [(0 if c is injected else rank, c) for rank, c in enumerate(candidates)]


GAP_EMPTY_DENSITY_THRESHOLD = 0.01
MIN_MEANINGFUL_GAP = 2


def _longest_cyclic_true_run(flags: np.ndarray) -> tuple[int, int]:
    """Longest contiguous run of True in a 1D boolean array, treating the
    array as cyclic (the run may wrap from the end back to the start).
    Returns (start_index, run_length); length 0 if nothing is True. Used to
    find the packing gutter within one period, which can straddle whatever
    arbitrary point was chosen as local position 0.
    """
    n = flags.size
    if n == 0 or not flags.any():
        return 0, 0
    if flags.all():
        return 0, n
    doubled = np.concatenate([flags, flags])
    best_start, best_len = 0, 0
    run_start = None
    for i in range(2 * n):
        if doubled[i]:
            if run_start is None:
                run_start = i
            run_len = i - run_start + 1
            if run_len > best_len and run_len <= n:
                best_len = run_len
                best_start = run_start % n
        else:
            run_start = None
    return best_start, best_len


def _refine_cell_span(density: np.ndarray, axis_result: "AxisResult", length: int) -> tuple[int, int]:
    """A detected fundamental period is the cell-to-cell *pitch*, which is
    the right value for stepping/counting cells but is not automatically
    the right value for a frame's own box size: real atlases are often
    packed with a gap between cells, and a frame box that includes half of
    that gap is visibly off-center from the actual sprite content inside it
    (spec section 27 explicitly models frame size and spacing as separate
    fields; this had never actually been computed before, always reporting
    zero spacing and letting the raw pitch stand in as frame size).

    This looks for the sub-region of one period that has *zero* content in
    literally every repeat (max, not mean, across repeats -- a position
    only counts as gutter if no single repeat ever has content there). Real
    animation content legitimately shifts within its cell from frame to
    frame -- spec section 11 requires that movement stay part of the frame,
    not get cropped out -- so only a gap that's empty in *every* repeat can
    safely be excluded from the frame box; anything an individual frame
    actually uses stays inside it.
    """
    h = axis_result.cell_size
    off = axis_result.offset
    n = axis_result.count
    if h <= 0 or n <= 1 or length <= 0:
        return h, 0

    local_max = np.zeros(h, dtype=np.float64)
    has_sample = np.zeros(h, dtype=bool)
    for p in range(h):
        idxs = off + np.arange(n) * h + p
        idxs = idxs[(idxs >= 0) & (idxs < length)]
        if idxs.size:
            local_max[p] = density[idxs].max()
            has_sample[p] = True

    is_gap = has_sample & (local_max <= GAP_EMPTY_DENSITY_THRESHOLD)
    gap_start, gap_len = _longest_cyclic_true_run(is_gap)

    if gap_len < MIN_MEANINGFUL_GAP or gap_len > h - MIN_CELL_SIZE:
        return h, 0

    content_size = h - gap_len
    content_offset = (gap_start + gap_len) % h
    return content_size, content_offset


def _refine_axis_result(density: np.ndarray, axis_result: "AxisResult", length: int) -> "AxisResult":
    content_size, content_offset = _refine_cell_span(density, axis_result, length)
    if content_offset == 0 and content_size == axis_result.cell_size:
        return axis_result
    new_offset = axis_result.offset + content_offset
    return AxisResult(
        content_size, new_offset, axis_result.count, axis_result.score, length,
        pitch=axis_result.cell_size,
    )


def _refine_axis_results_safely(
    content_mask: np.ndarray,
    col_density: np.ndarray,
    row_density: np.ndarray,
    col_result: "AxisResult",
    row_result: "AxisResult",
    width: int,
    height: int,
    diagnostics: list[str],
) -> tuple["AxisResult", "AxisResult", list[Frame], int, int]:
    """Apply _refine_axis_result's packing-gutter trimming to both axes, but
    only keep it if doing so doesn't reduce the number of detected frames.

    _refine_cell_span's whole job is meant to be cosmetic: tighten each
    frame's own bounding box around a genuine inter-frame gutter, without
    changing which grid cells count as occupied. Real testing found a case
    where that assumption broke: it identified a plausible-looking small
    gap, but the offset shift that implied ended up straddling real
    per-frame content once the grid was rebuilt around it, causing whole
    frames that were correctly counted *before* refinement to silently
    fall below the occupancy threshold and disappear -- an actual
    regression, not a cosmetic tightening. A genuine gutter refinement
    should never need to sacrifice frames to apply, so "the refined
    rebuild has fewer frames than the unrefined one" is a cheap, reliable
    signal that this particular refinement doesn't line up with the real
    content -- keeping the unrefined boundaries is the safe response.
    """
    unrefined_frames, unrefined_cols, unrefined_rows = _build_frames(
        content_mask, col_result, row_result, width, height
    )

    refined_col = _refine_axis_result(col_density, col_result, width)
    refined_row = _refine_axis_result(row_density, row_result, height)
    if refined_col.pitch == refined_col.cell_size and refined_row.pitch == refined_row.cell_size:
        return col_result, row_result, unrefined_frames, unrefined_cols, unrefined_rows

    refined_frames, refined_cols, refined_rows = _build_frames(
        content_mask, refined_col, refined_row, width, height
    )
    if len(refined_frames) < len(unrefined_frames):
        diagnostics.append(
            f"Packing-gutter refinement rejected: would have reduced frame count "
            f"from {len(unrefined_frames)} to {len(refined_frames)} -- keeping the "
            "unrefined frame boundaries instead."
        )
        return col_result, row_result, unrefined_frames, unrefined_cols, unrefined_rows

    diagnostics.append(
        f"Packing gutter detected: frame size {refined_col.cell_size}x{refined_row.cell_size} "
        f"within pitch {refined_col.pitch}x{refined_row.pitch} "
        f"(spacing {refined_col.pitch - refined_col.cell_size}x{refined_row.pitch - refined_row.cell_size})."
    )
    return refined_col, refined_row, refined_frames, refined_cols, refined_rows


def _block_min_downsample(mask: np.ndarray, block: int) -> np.ndarray:
    """Downsample a boolean mask by ``block``, marking a cell occupied only
    if *every* pixel inside it is occupied.

    The direction of pooling matters here. Max-pooling would happily merge
    two genuinely separate frames whenever the gutter between them is
    thinner than one downsampled block, manufacturing a false "single blob"
    reading -- exactly the kind of false positive this whole check exists
    to avoid on *real* atlases. Min-pooling can instead only ever fragment
    a real blob into more (smaller) pieces than it truly has, never fuse
    two separate ones together, so any error it introduces pushes toward
    *not* triggering the single-sprite check rather than wrongly
    triggering it on a real multi-frame grid.
    """
    if block <= 1:
        return mask
    h, w = mask.shape
    pad_h = (-h) % block
    pad_w = (-w) % block
    if pad_h or pad_w:
        mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
    hh, ww = mask.shape
    reshaped = mask.reshape(hh // block, block, ww // block, block)
    return reshaped.all(axis=(1, 3))


def _label_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Exact 8-connected component labeling via BFS.

    Only ever called on a small, block-min-downsampled mask (see
    _count_significant_components, capped at SINGLE_SPRITE_MAX_WORKING_DIM
    per side), so a plain BFS is simple, unambiguously correct, and still
    fast -- no need for a vectorized approximation, and no new dependency
    (e.g. scipy) just for this one check.
    """
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    current_label = 0
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    for y0 in range(h):
        for x0 in range(w):
            if not mask[y0, x0] or labels[y0, x0] != 0:
                continue
            current_label += 1
            labels[y0, x0] = current_label
            stack = [(y0, x0)]
            while stack:
                y, x = stack.pop()
                for dy, dx in offsets:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and labels[ny, nx] == 0:
                        labels[ny, nx] = current_label
                        stack.append((ny, nx))
    return labels, current_label


def _count_significant_components(
    mask: np.ndarray,
    min_area_fraction: float = SINGLE_SPRITE_MIN_AREA_FRACTION,
    max_dim: int = SINGLE_SPRITE_MAX_WORKING_DIM,
) -> tuple[int, float, float]:
    """Number of separate connected regions of content in a boolean
    occupancy mask, the fraction of all occupied pixels held by the single
    largest one, and that largest component's own fill ratio (its pixel
    count divided by the area of its bounding box).

    Downsamples to at most ``max_dim`` per side first (see
    _block_min_downsample) purely so this stays fast and O(1) regardless of
    the atlas's real resolution (up to 8192px per the spec) -- all three
    numbers are stable under this direction of downsampling.

    The bbox fill ratio is what separates a real, densely-packed atlas
    (every frame's content touches its neighbours, so the dominant
    component is essentially one solid rectangle -- fill ratio close to
    1.0) from a single sprite/character (an organic silhouette with real
    negative space around limbs/edges even within its own tight bounding
    box -- fill ratio noticeably lower). Both cases can show the same
    ~100% *dominance* (see _looks_like_single_sprite), so dominance alone
    can't tell them apart; shape regularity can.
    """
    if not mask.any():
        return 0, 0.0, 0.0

    h, w = mask.shape
    block = max(1, -(-max(h, w) // max_dim))  # ceil division
    small = _block_min_downsample(mask, block)

    if not small.any():
        # Min-pooling erased everything (content is thinner than one block
        # everywhere) -- no reliable connectivity signal either way.
        return 0, 0.0, 0.0

    labels, num = _label_components(small)
    if num == 0:
        return 0, 0.0, 0.0

    counts = np.bincount(labels.ravel())[1:]  # drop background label 0
    total = int(counts.sum())
    if total == 0:
        return 0, 0.0, 0.0

    min_area = max(1.0, total * min_area_fraction)
    significant = int((counts >= min_area).sum())
    largest_fraction = float(counts.max() / total)

    biggest_label = int(np.argmax(counts)) + 1
    ys, xs = np.where(labels == biggest_label)
    bbox_area = (int(ys.max()) - int(ys.min()) + 1) * (int(xs.max()) - int(xs.min()) + 1)
    bbox_fill = float(counts.max() / bbox_area) if bbox_area else 0.0

    return significant, largest_fraction, bbox_fill


def _looks_like_single_sprite(
    content_mask: np.ndarray, sensitivity: int = SENSITIVITY_DEFAULT
) -> tuple[bool, bool, str]:
    """Returns (looks_single, confident_single, detail).

    ``looks_single`` is True when the content is dominated by one connected
    object rather than spread across several separate frame-sized islands
    -- deliberately keyed on the *dominant component's share of total
    content* rather than a hard cap on component count: a real N-frame
    atlas with roughly comparable content per frame naturally has its
    largest single island holding only about 1/N of all occupied pixels,
    however many small extra islands (particles, effects -- spec section 4)
    exist inside any one frame. A single sprite/sticker has one dominant
    island holding nearly all of it, no matter how many tiny disconnected
    specks (dust, antialiasing, a few sparks) sit around it.

    ``looks_single`` alone isn't safe to act on though: testing against
    real atlases found some are packed with zero gutter, so every frame's
    content touches its neighbours and the *entire* atlas reads as one
    dominant island too -- identical to a single sprite on this signal
    alone. ``confident_single`` adds the bbox fill-ratio check (see
    _count_significant_components) to tell those apart: a real touching-
    frames atlas is a solid rectangular block (high fill), while a single
    sprite is an organic silhouette (lower fill). Only ``confident_single``
    is safe to use for an automatic frame-count override; ``looks_single``
    alone is still useful as a softer confidence/warning signal.

    ``sensitivity`` (0-100, see SENSITIVITY_DEFAULT) controls how low the
    fill ratio has to be before ``confident_single`` fires -- there is no
    fixed cutoff that's correct for every atlas library (see
    SINGLE_SPRITE_DOMINANCE_THRESHOLD's comment block), so the caller gets
    to decide where on that tradeoff to sit.
    """
    num_components, largest_fraction, bbox_fill = _count_significant_components(content_mask)
    looks_single = num_components >= 1 and largest_fraction >= SINGLE_SPRITE_DOMINANCE_THRESHOLD
    fill_threshold = _fill_ratio_threshold_for_sensitivity(sensitivity)
    confident_single = looks_single and bbox_fill < fill_threshold
    detail = (
        f"{num_components} significant connected region(s), "
        f"largest holds {largest_fraction:.0%} of all occupied pixels, "
        f"bbox fill {bbox_fill:.0%} (threshold {fill_threshold:.0%} at sensitivity {sensitivity})"
    )
    return looks_single, confident_single, detail


def _search_axis(evidence: np.ndarray, length: int, min_cell: int = MIN_CELL_SIZE) -> AxisResult:
    """Pick the fundamental period from the evidence curve's autocorrelation
    (robust because it is aggregated over the *whole* signal, not just a
    handful of sample points), then refine offset/count for that period with
    a local search. Comparing candidate cell sizes against each other using
    only their few boundary-evidence samples was tried first and is fragile:
    a coarse grid with only 1-2 internal boundaries can randomly outscore
    the true, finer grid just by sampling a lucky point. Autocorrelation
    avoids that because it is computed from every overlapping offset in the
    signal, so a real period wins on volume of evidence, not luck.
    """
    return _search_axis_candidates(evidence, length, min_cell, top_k=1)[0]


def _build_content_mask(
    rgb: np.ndarray, alpha: np.ndarray, diagnostics: list[str]
) -> tuple[list[tuple[np.ndarray, float]], np.ndarray]:
    """Build the occupancy mask(s) used to tell "real content" apart from
    empty atlas space -- shared by both automatic detection and manual grid
    overrides (spec sections 4 and 6: alpha transparency is authoritative
    when usable, background-color estimation is a fallback, never blended
    with alpha so a clean alpha signal doesn't get diluted).
    """
    height, width = rgb.shape[0], rgb.shape[1]
    masks: list[tuple[np.ndarray, float]] = []

    alpha_usable = has_alpha_variation(alpha)
    if alpha_usable:
        alpha_mask = occupancy_from_alpha(alpha)
        weight = mask_informativeness(alpha_mask)
        masks.append((alpha_mask, weight))
        diagnostics.append("Alpha channel carries transparency: using it as the primary detection signal.")
    else:
        diagnostics.append("No usable alpha transparency detected; relying on background color / edges.")
        bg_color = estimate_background_color(rgb)
        color_mask = occupancy_from_color(rgb, bg_color)
        color_fraction = float(color_mask.mean())
        # A background-color guess that matches almost everything or almost
        # nothing isn't telling us anything useful -- discard it.
        if 0.02 < color_fraction < 0.98:
            color_weight = mask_informativeness(color_mask)
            masks.append((color_mask, color_weight))
            diagnostics.append(
                f"Estimated background color {tuple(int(c) for c in bg_color)}, "
                f"occupancy fraction {color_fraction:.2f}."
            )
        else:
            diagnostics.append(
                "Background-color estimate was not informative (uniform match); "
                "falling back to edge-based seam detection."
            )

    # Determine which raw mask best represents "real content" for per-cell
    # emptiness checks -- prefer alpha (ground truth transparency) when
    # available, otherwise the background-color mask, otherwise assume every
    # cell is occupied (we have no way to tell).
    if masks:
        content_mask = masks[0][0]
    else:
        content_mask = np.ones((height, width), dtype=bool)

    return masks, content_mask


def _check_single_sprite(
    masks: list[tuple[np.ndarray, float]],
    content_mask: np.ndarray,
    diagnostics: list[str],
    sensitivity: int = SENSITIVITY_DEFAULT,
) -> tuple[bool, bool, str]:
    """Run _looks_like_single_sprite, but only when there's a real occupancy
    signal to check. When neither alpha transparency nor a background-color
    estimate was usable, _build_content_mask falls back to an
    all-pixels-occupied mask ("we have no way to tell") -- treating that
    fallback as "one giant connected component" would be a category error,
    not a real single-sprite reading, and would incorrectly veto every grid
    on a fully opaque atlas with no background contrast. Skip the check
    entirely in that case and let the frame-count cap (MAX_PLAUSIBLE_FRAMES)
    remain the only safety net for that specific case, same as before.

    Returns (looks_single, confident_single, detail) -- see
    _looks_like_single_sprite for what each flag is safe to use for.
    """
    if not masks:
        detail = "no occupancy signal available (fully opaque, no background contrast) -- connectivity check skipped"
        diagnostics.append(f"Connectivity check: {detail}.")
        return False, False, detail

    looks_single, confident_single, detail = _looks_like_single_sprite(content_mask, sensitivity)
    diagnostics.append(f"Connectivity check: {detail}.")
    return looks_single, confident_single, detail


def detect(
    rgba: np.ndarray, diagnostics: list[str] | None = None, sensitivity: int = SENSITIVITY_DEFAULT
) -> AtlasAnalysis:
    if diagnostics is None:
        diagnostics = []

    height, width = rgba.shape[0], rgba.shape[1]
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]

    masks, content_mask = _build_content_mask(rgb, alpha, diagnostics)
    is_single_sprite, confident_single_sprite, single_sprite_detail = _check_single_sprite(
        masks, content_mask, diagnostics, sensitivity
    )

    col_edge, row_edge = gradient_energy(rgb)

    col_evidence = _build_axis_evidence(masks, axis=0, edge_energy=col_edge)
    row_evidence = _build_axis_evidence(masks, axis=1, edge_energy=row_edge)

    col_result = _search_axis(col_evidence, width)
    row_result = _search_axis(row_evidence, height)

    diagnostics.append(
        f"Candidate grid: {col_result.count}x{row_result.count} "
        f"cell={col_result.cell_size}x{row_result.cell_size} "
        f"col_score={col_result.score:.2f} row_score={row_result.score:.2f}"
    )

    col_density, row_density = density_profiles(content_mask)
    col_result, row_result, frames, trimmed_cols, trimmed_rows = _refine_axis_results_safely(
        content_mask, col_density, row_density, col_result, row_result, width, height, diagnostics
    )
    was_multi_frame = len(frames) > 1
    frames, col_result, row_result, trimmed_cols, trimmed_rows = _cap_implausible_grid(
        frames, col_result, row_result, trimmed_cols, trimmed_rows, content_mask, width, height, diagnostics,
        confident_single_sprite=confident_single_sprite,
    )
    auto_corrected_single_sprite = confident_single_sprite and was_multi_frame and len(frames) <= 1

    confidence = _score_confidence(
        col_result, row_result, frames, trimmed_cols, trimmed_rows,
        is_single_sprite=is_single_sprite,
    )

    warnings: list[str] = []
    if not frames:
        warnings.append("No animation frames could be detected.")
    elif confidence < LOW_CONFIDENCE_THRESHOLD:
        warnings.append(
            "Atlas detected, but the frame layout is uncertain. "
            "Please verify the detected frame boundaries."
        )
    if auto_corrected_single_sprite:
        warnings.append(
            "This looked like a single image rather than a multi-frame "
            "animation atlas, so it was automatically treated as one "
            "frame. Use Grid Override if this is wrong."
        )
    elif is_single_sprite and len(frames) > 1:
        warnings.append(
            "This looks like it may be a single image rather than a "
            "multi-frame animation atlas. If so, use Grid Override with "
            "1 column and 1 row."
        )

    diagnostics.append(f"Frames detected: {len(frames)}  Confidence: {confidence:.2f}")

    analysis = AtlasAnalysis(
        image_width=width,
        image_height=height,
        frame_width=col_result.cell_size,
        frame_height=row_result.cell_size,
        rows=trimmed_rows,
        columns=trimmed_cols,
        frame_count=len(frames),
        horizontal_spacing=max(0, col_result.pitch - col_result.cell_size),
        vertical_spacing=max(0, row_result.pitch - row_result.cell_size),
        margin_left=col_result.leftover_start,
        margin_right=col_result.leftover_end,
        margin_top=row_result.leftover_start,
        margin_bottom=row_result.leftover_end,
        detection_confidence=confidence,
        frames=frames,
        warnings=warnings,
        diagnostics=diagnostics,
    )
    return analysis


def detect_joint(
    rgba: np.ndarray, diagnostics: list[str] | None = None, sensitivity: int = SENSITIVITY_DEFAULT
) -> AtlasAnalysis:
    """Alternative detection pipeline (spec section 30): instead of picking
    the best column period and best row period independently, keep each
    axis's top few autocorrelation candidates and score every (columns,
    rows) combination together. This lets a strong, unambiguous signal on
    one axis help resolve genuine ambiguity on the other -- something the
    default independent-axis pipeline (``detect``) structurally can't do,
    since it commits to a per-axis winner before ever looking at the other
    axis. It evaluates several candidate grids instead of one, so it's
    offered as a selectable alternative rather than replacing ``detect``.
    """
    if diagnostics is None:
        diagnostics = []

    height, width = rgba.shape[0], rgba.shape[1]
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]

    masks, content_mask = _build_content_mask(rgb, alpha, diagnostics)
    is_single_sprite, confident_single_sprite, single_sprite_detail = _check_single_sprite(
        masks, content_mask, diagnostics, sensitivity
    )

    col_edge, row_edge = gradient_energy(rgb)
    col_evidence = _build_axis_evidence(masks, axis=0, edge_energy=col_edge)
    row_evidence = _build_axis_evidence(masks, axis=1, edge_energy=row_edge)

    col_candidates = _search_axis_candidates(col_evidence, width, include_divisor_fallback=True)
    row_candidates = _search_axis_candidates(row_evidence, height, include_divisor_fallback=True)
    col_top, row_top = col_candidates[0], row_candidates[0]

    # Margin computed against the *original*, pre-injection candidate lists
    # -- appending never changes index 0/1, so this stays valid as "how
    # confident is this axis's own top pick" even after injection below,
    # and is reused later for the single-sprite-veto rescue check too.
    col_margin = _axis_candidate_margin(col_candidates)
    row_margin = _axis_candidate_margin(row_candidates)

    # Cross-axis injection (see _inject_cross_axis_candidate): try one
    # axis's own top candidate cell size on the OTHER axis too, in case
    # that other axis's own periodicity signal picked a spurious period
    # (e.g. an internal symmetry in the sprite's pose competes with the
    # true frame boundary, or there simply aren't enough repeats on that
    # axis for autocorrelation to be reliable) while this axis's read is
    # confidently correct.
    #
    # Gated on the DONOR axis's own margin (not just "try it both ways
    # unconditionally") -- tried unconditionally first and it regressed a
    # real case: on an atlas with a very short, only-2-repeat row axis, the
    # row axis's own top candidate was itself unreliable (weak, ambiguous
    # signal) and injecting it into the columns axis let it hijack an
    # already-correct, well-supported column read. Only letting a
    # confidently-ahead axis donate its top pick to the other one preserves
    # the intended direction (a *reliable* signal rescuing an *ambiguous*
    # one) without ever risking the reverse.
    row_candidates, row_injected = (
        _inject_cross_axis_candidate(row_candidates, col_top, row_evidence, height)
        if col_margin >= AXIS_MARGIN_OVERRIDE_THRESHOLD and col_top.count >= AXIS_DONOR_MIN_REPEATS
        else (row_candidates, None)
    )
    col_candidates, col_injected = (
        _inject_cross_axis_candidate(col_candidates, row_top, col_evidence, width)
        if row_margin >= AXIS_MARGIN_OVERRIDE_THRESHOLD and row_top.count >= AXIS_DONOR_MIN_REPEATS
        else (col_candidates, None)
    )
    if row_injected is not None:
        diagnostics.append(
            f"Cross-axis candidate injected for rows: cell={row_injected.cell_size} "
            f"(from columns' own top pick, margin={col_margin:.2f}) offset={row_injected.offset} "
            f"count={row_injected.count} score={row_injected.score:.3f}."
        )
    if col_injected is not None:
        diagnostics.append(
            f"Cross-axis candidate injected for columns: cell={col_injected.cell_size} "
            f"(from rows' own top pick, margin={row_margin:.2f}) offset={col_injected.offset} "
            f"count={col_injected.count} score={col_injected.score:.3f}."
        )

    diagnostics.append(
        f"Joint search: {len(col_candidates)} column candidate(s) x "
        f"{len(row_candidates)} row candidate(s) = "
        f"{len(col_candidates) * len(row_candidates)} grid(s) evaluated."
    )

    # See AXIS_MARGIN_OVERRIDE_THRESHOLD's comment block: when both axes'
    # own top candidate is unambiguously ahead of its runner-up AND tiles
    # the image almost exactly, that's independent structural evidence
    # strong enough to let a multi-frame grid stand even when the
    # connectivity-based single-sprite veto alone would reject it --
    # restricted to exactly the rank-(0,0) combination (each axis's own
    # individual best), never a compromise pick further down the ranking.
    axis_confident_grid = (
        col_margin >= AXIS_MARGIN_OVERRIDE_THRESHOLD
        and row_margin >= AXIS_MARGIN_OVERRIDE_THRESHOLD
        and abs(_axis_leftover(col_candidates[0], width)) <= AXIS_LEFTOVER_OVERRIDE_MAX
        and abs(_axis_leftover(row_candidates[0], height)) <= AXIS_LEFTOVER_OVERRIDE_MAX
    )
    if confident_single_sprite and axis_confident_grid:
        diagnostics.append(
            f"Single-sprite veto may be bypassed for the rank-(0,0) grid candidate: "
            f"col margin={col_margin:.2f} row margin={row_margin:.2f} "
            f"(threshold {AXIS_MARGIN_OVERRIDE_THRESHOLD}), both axes tile the image "
            "almost exactly -- treating this as strong enough independent evidence "
            "of a deliberate grid despite the connectivity check."
        )

    best_col = best_row = None
    best_frames: list[Frame] = []
    best_cols = best_rows = 0
    best_joint_score = -1.0
    best_used_axis_override = False

    col_ranked = _candidates_with_rank(col_candidates, col_injected)
    row_ranked = _candidates_with_rank(row_candidates, row_injected)

    for col_rank, col_result in col_ranked:
        for row_rank, row_result in row_ranked:
            frames, trimmed_cols, trimmed_rows = _build_frames(
                content_mask, col_result, row_result, width, height
            )
            if not frames or len(frames) > MAX_PLAUSIBLE_FRAMES:
                continue
            # Identity check (not col_rank/row_rank == 0), since an
            # injected cross-axis candidate also reports rank 0 -- the
            # single-sprite-veto rescue below must only ever apply to each
            # axis's own actual top pick (col_candidates[0]/row_
            # candidates[0]), the exact combination axis_confident_grid was
            # computed against, never a rank-tied cross-axis substitute.
            this_is_rescued_candidate = (
                axis_confident_grid and col_result is col_top and row_result is row_top
            )
            if confident_single_sprite and len(frames) > 1 and not this_is_rescued_candidate:
                continue
            joint_score = _joint_grid_score(
                col_result, row_result, frames, trimmed_cols, trimmed_rows, col_rank, row_rank
            )
            diagnostics.append(
                f"  candidate {col_result.count}x{row_result.count} "
                f"cell={col_result.cell_size}x{row_result.cell_size} "
                f"rank=({col_rank},{row_rank}) joint_score={joint_score:.3f}"
            )
            if joint_score > best_joint_score:
                best_joint_score = joint_score
                best_col, best_row = col_result, row_result
                best_frames, best_cols, best_rows = frames, trimmed_cols, trimmed_rows
                best_used_axis_override = this_is_rescued_candidate and len(frames) > 1

    if best_used_axis_override:
        diagnostics.append(
            f"Single-sprite veto bypassed: kept {best_cols}x{best_rows} "
            f"({len(best_frames)} frames) instead of collapsing to one frame."
        )
        # Both connectivity-based signals exist purely to catch a single
        # sprite masquerading as a grid -- having just overridden that
        # verdict with independent, purely periodicity-based evidence (see
        # AXIS_MARGIN_OVERRIDE_THRESHOLD), letting either one still lower
        # confidence or attach the softer "might be a single image"
        # warning below would undercut the override rather than complement
        # it.
        confident_single_sprite = False
        is_single_sprite = False

    if best_col is None:
        # Every candidate combination came up empty -- either none produced
        # any frames at all, all exceeded MAX_PLAUSIBLE_FRAMES, or (when
        # confident_single_sprite is True) every multi-frame candidate was
        # rejected because the content is a single sprite, not a grid. Fall
        # back to treating the whole image as one frame rather than
        # reporting nothing, or a grid known to be wrong.
        if confident_single_sprite:
            diagnostics.append(
                f"All multi-frame candidates rejected -- {single_sprite_detail}. "
                "Falling back to the whole image as a single frame."
            )
        best_col = AxisResult(width, 0, 1, 0.0, width)
        best_row = AxisResult(height, 0, 1, 0.0, height)
        best_frames, best_cols, best_rows = _build_frames(
            content_mask, best_col, best_row, width, height
        )

    # Gap/spacing refinement (see _refine_cell_span) is applied only to the
    # already-selected winner, not to every candidate before scoring --
    # refining every candidate first was tried and shrinks candidates by
    # different amounts, which can shuffle the fill-ratio/squareness
    # comparison between two close-scoring candidates (a harmonic row
    # period could then edge out the correct one on a fill/squareness
    # technicality it wouldn't have won with the same, unrefined pitch both
    # candidates were actually ranked on). Applying it once, after the
    # ranking that was validated on real atlases is already decided, gets
    # the same offset/centering fix without perturbing that ranking.
    col_density, row_density = density_profiles(content_mask)
    best_col, best_row, best_frames, best_cols, best_rows = _refine_axis_results_safely(
        content_mask, col_density, row_density, best_col, best_row, width, height, diagnostics
    )

    confidence = _score_confidence(
        best_col, best_row, best_frames, best_cols, best_rows,
        is_single_sprite=is_single_sprite,
    )

    auto_corrected_single_sprite = confident_single_sprite and len(best_frames) <= 1

    warnings: list[str] = []
    if not best_frames:
        warnings.append("No animation frames could be detected.")
    elif confidence < LOW_CONFIDENCE_THRESHOLD:
        warnings.append(
            "Atlas detected, but the frame layout is uncertain. "
            "Please verify the detected frame boundaries."
        )
    if auto_corrected_single_sprite:
        warnings.append(
            "This looked like a single image rather than a multi-frame "
            "animation atlas, so it was automatically treated as one "
            "frame. Use Grid Override if this is wrong."
        )
    elif is_single_sprite and len(best_frames) > 1:
        warnings.append(
            "This looks like it may be a single image rather than a "
            "multi-frame animation atlas. If so, use Grid Override with "
            "1 column and 1 row."
        )

    diagnostics.append(
        f"Joint search selected: {best_cols}x{best_rows} "
        f"cell={best_col.cell_size}x{best_row.cell_size}  "
        f"Frames detected: {len(best_frames)}  Confidence: {confidence:.2f}"
    )

    return AtlasAnalysis(
        image_width=width,
        image_height=height,
        frame_width=best_col.cell_size,
        frame_height=best_row.cell_size,
        rows=best_rows,
        columns=best_cols,
        frame_count=len(best_frames),
        horizontal_spacing=max(0, best_col.pitch - best_col.cell_size),
        vertical_spacing=max(0, best_row.pitch - best_row.cell_size),
        margin_left=best_col.leftover_start,
        margin_right=best_col.leftover_end,
        margin_top=best_row.leftover_start,
        margin_bottom=best_row.leftover_end,
        detection_confidence=confidence,
        frames=best_frames,
        warnings=warnings,
        diagnostics=diagnostics,
    )


JOINT_RANK_PENALTY = 0.08


def _joint_grid_score(
    col_result: AxisResult,
    row_result: AxisResult,
    frames: list[Frame],
    cols: int,
    rows: int,
    col_rank: int,
    row_rank: int,
) -> float:
    """Score a full (columns, rows) grid candidate as a whole, on top of
    each axis's own independent evidence -- this is what lets the joint
    search prefer a combination other than the two per-axis winners, when
    pairing a slightly-weaker candidate on one axis with a particular
    candidate on the other produces a noticeably more regular, better-filled
    grid than either axis's independent top choice would.

    ``col_rank``/``row_rank`` are each candidate's position in its axis's
    own autocorrelation-based ranking (0 = the period ``detect`` would have
    picked). That ranking already embeds harmonic-aware logic tuned to
    avoid locking onto the wrong period (see _find_period_candidates), which
    the raw per-candidate score here does not fully capture on its own --
    on at least one real case, a non-fundamental period scored marginally
    higher than the true one. A rank penalty means fill ratio and
    squareness can still decide between comparably-ranked combinations
    (e.g. deviating on columns vs. deviating on rows), but can't casually
    override a clearly-preferred per-axis period on a marginal score edge.
    """
    axis_score = max(0.0, min(1.0, (col_result.score + row_result.score) / 2.0))

    total_cells = cols * rows
    fill_ratio = len(frames) / total_cells if total_cells else 0.0
    fill_score = min(1.0, 0.5 + fill_ratio * 0.5)

    # Mild soft prior, not a hard rule: real animation frames are rarely
    # wildly non-square, so mostly-square cells break near-ties in favor of
    # the more plausible sprite shape. Weighted low enough that it can't
    # override a clearly stronger axis-evidence candidate.
    cw, ch = col_result.cell_size, row_result.cell_size
    squareness = 1.0 - abs(cw - ch) / max(cw, ch)

    base = 0.55 * axis_score + 0.25 * fill_score + 0.20 * squareness
    return base - JOINT_RANK_PENALTY * (col_rank + row_rank)


def build_manual_grid(
    rgba: np.ndarray, columns: int, rows: int, diagnostics: list[str] | None = None
) -> AtlasAnalysis:
    """Build an AtlasAnalysis from a user-specified column/row count instead
    of running automatic detection. Used as an escape hatch when automatic
    detection is wrong or uncertain -- e.g. atlases with very few repeated
    frames, where periodicity detection has little signal to work with
    (see grid_detector module docstring and _find_period_candidates).

    The grid is divided evenly (width // columns, height // rows); any
    leftover pixels become margin on the right/bottom, matching how
    automatic detection reports uneven leftovers. Occupancy-based trimming
    of fully-empty rows/columns and individually-empty cells still applies,
    so specifying a grid larger than the actual content is safe.
    """
    if diagnostics is None:
        diagnostics = []

    if columns < 1 or rows < 1:
        raise ValueError("Columns and rows must each be at least 1.")

    height, width = rgba.shape[0], rgba.shape[1]
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]

    cw = width // columns
    ch = height // rows
    if cw < 1 or ch < 1:
        raise ValueError(
            f"A {columns}x{rows} grid doesn't fit a {width}x{height} image "
            "(each cell would be smaller than 1 pixel)."
        )

    diagnostics.append(f"Manual grid override: {columns}x{rows} requested by user.")

    _, content_mask = _build_content_mask(rgb, alpha, diagnostics)

    col_result = AxisResult(cell_size=cw, offset=0, count=columns, score=1.0, length=width)
    row_result = AxisResult(cell_size=ch, offset=0, count=rows, score=1.0, length=height)

    frames, trimmed_cols, trimmed_rows = _build_frames(
        content_mask, col_result, row_result, width, height
    )

    warnings: list[str] = []
    if not frames:
        warnings.append("No animation frames could be detected.")

    diagnostics.append(f"Manual grid produced {len(frames)} frame(s).")

    return AtlasAnalysis(
        image_width=width,
        image_height=height,
        frame_width=cw,
        frame_height=ch,
        rows=trimmed_rows,
        columns=trimmed_cols,
        frame_count=len(frames),
        horizontal_spacing=0,
        vertical_spacing=0,
        margin_left=col_result.leftover_start,
        margin_right=col_result.leftover_end,
        margin_top=row_result.leftover_start,
        margin_bottom=row_result.leftover_end,
        # The user specified this grid explicitly, so there's no detection
        # uncertainty to report -- confidence is definitionally 1.0 and the
        # "uncertain layout" warning never applies here.
        detection_confidence=1.0,
        frames=frames,
        warnings=warnings,
        diagnostics=diagnostics,
    )


def build_from_frames(
    base_analysis: AtlasAnalysis, frames: list[Frame], diagnostics: list[str] | None = None
) -> AtlasAnalysis:
    """Build a new AtlasAnalysis from a user-edited frame list -- used when
    the user manually drags a detected grid boundary line in the atlas
    preview (a finer-grained correction than Grid Override's uniform
    column/row count: this can nudge one shared boundary without touching
    the rest of the grid). Pure geometry -- doesn't touch the atlas image
    or re-run any detection, since the user has already specified exactly
    where every frame boundary belongs; ``rows``/``columns``/spacing/margin
    stats are carried over from ``base_analysis`` unchanged since dragging
    a boundary reshapes cells without adding or removing any (frame count
    and topology are always preserved by construction -- see
    AtlasView._commit_line_drag).
    """
    if diagnostics is None:
        diagnostics = []

    diagnostics.append(f"Manual boundary adjustment applied: {len(frames)} frame(s).")

    if not frames:
        return AtlasAnalysis(
            image_width=base_analysis.image_width,
            image_height=base_analysis.image_height,
            frame_width=base_analysis.frame_width,
            frame_height=base_analysis.frame_height,
            rows=base_analysis.rows,
            columns=base_analysis.columns,
            frame_count=0,
            horizontal_spacing=base_analysis.horizontal_spacing,
            vertical_spacing=base_analysis.vertical_spacing,
            margin_left=base_analysis.margin_left,
            margin_right=base_analysis.margin_right,
            margin_top=base_analysis.margin_top,
            margin_bottom=base_analysis.margin_bottom,
            detection_confidence=1.0,
            frames=[],
            warnings=["No animation frames could be detected."],
            diagnostics=diagnostics,
        )

    # Every previewed/exported frame is padded onto one shared canvas (spec
    # sections 11 & 17) -- recompute it as the largest edited frame so
    # growing one frame by dragging a boundary never gets silently clipped
    # on export.
    frame_width = max(f.width for f in frames)
    frame_height = max(f.height for f in frames)

    return AtlasAnalysis(
        image_width=base_analysis.image_width,
        image_height=base_analysis.image_height,
        frame_width=frame_width,
        frame_height=frame_height,
        rows=base_analysis.rows,
        columns=base_analysis.columns,
        frame_count=len(frames),
        horizontal_spacing=base_analysis.horizontal_spacing,
        vertical_spacing=base_analysis.vertical_spacing,
        margin_left=base_analysis.margin_left,
        margin_right=base_analysis.margin_right,
        margin_top=base_analysis.margin_top,
        margin_bottom=base_analysis.margin_bottom,
        # The user just manually verified/corrected these boundaries by
        # hand -- there's no detection uncertainty left to report.
        detection_confidence=1.0,
        frames=frames,
        warnings=[],
        diagnostics=diagnostics,
    )


def _cap_implausible_grid(
    frames: list[Frame],
    col_result: AxisResult,
    row_result: AxisResult,
    cols: int,
    rows: int,
    content_mask: np.ndarray,
    width: int,
    height: int,
    diagnostics: list[str],
    confident_single_sprite: bool = False,
) -> tuple[list[Frame], AxisResult, AxisResult, int, int]:
    """Safety net for automatic detection only (never applied to a manual
    grid override, which is an explicit user request): fall back to
    treating the whole image as a single frame, rather than reporting a
    grid that is almost certainly wrong, in two cases:

    1. More cells than any real animation atlas plausibly would have (see
       MAX_PLAUSIBLE_FRAMES) -- fine repeating texture mistaken for a grid.
    2. ``confident_single_sprite`` is True (see _looks_like_single_sprite):
       both the connectivity-dominance signal AND the bbox fill-ratio
       signal agree the content is a single organic-shaped object, not a
       grid of touching frames. This is the stronger of the two
       connectivity signals -- deliberately more cautious than plain
       ``is_single_sprite`` (used only for a confidence penalty elsewhere),
       specifically to avoid the regression found in testing where
       dominance alone also fires on real, densely-packed atlases.
    """
    reason = None
    if len(frames) > MAX_PLAUSIBLE_FRAMES:
        reason = (
            f"{len(frames)} cells is far more than any real animation atlas "
            "plausibly has -- almost certainly fine repeating texture, not "
            "real animation frames"
        )
    elif confident_single_sprite and len(frames) > 1:
        reason = "content is a single sprite (connectivity + shape check), not a multi-frame grid"

    if reason is None:
        return frames, col_result, row_result, cols, rows

    diagnostics.append(
        f"Rejected implausible grid ({cols}x{rows} = {len(frames)} frames) -- "
        f"{reason}. Falling back to the whole image as a single frame."
    )
    fallback_col = AxisResult(width, 0, 1, 0.0, width)
    fallback_row = AxisResult(height, 0, 1, 0.0, height)
    fb_frames, fb_cols, fb_rows = _build_frames(content_mask, fallback_col, fallback_row, width, height)
    return fb_frames, fallback_col, fallback_row, fb_cols, fb_rows


def _build_frames(
    content_mask: np.ndarray,
    col_result: AxisResult,
    row_result: AxisResult,
    width: int,
    height: int,
):
    cw, ch = col_result.cell_size, row_result.cell_size
    step_x, step_y = col_result.pitch, row_result.pitch
    ncols, nrows = col_result.count, row_result.count
    x0, y0 = col_result.offset, row_result.offset

    occupancy_grid = np.zeros((nrows, ncols), dtype=bool)
    for r in range(nrows):
        y1 = min(y0 + r * step_y, height)
        y2 = min(y1 + ch, height)
        if y2 <= y1:
            continue
        for c in range(ncols):
            x1 = min(x0 + c * step_x, width)
            x2 = min(x1 + cw, width)
            if x2 <= x1:
                continue
            cell = content_mask[y1:y2, x1:x2]
            occupancy_grid[r, c] = cell.size > 0 and (cell.mean() > EMPTY_CELL_OCCUPANCY_THRESHOLD)

    used_rows = np.where(occupancy_grid.any(axis=1))[0]
    used_cols = np.where(occupancy_grid.any(axis=0))[0]

    if used_rows.size == 0 or used_cols.size == 0:
        return [], 0, 0

    row_lo, row_hi = int(used_rows.min()), int(used_rows.max())
    col_lo, col_hi = int(used_cols.min()), int(used_cols.max())

    trimmed_rows = row_hi - row_lo + 1
    trimmed_cols = col_hi - col_lo + 1

    frames: list[Frame] = []
    index = 0
    for r in range(row_lo, row_hi + 1):
        for c in range(col_lo, col_hi + 1):
            if not occupancy_grid[r, c]:
                continue
            fx = x0 + c * step_x
            fy = y0 + r * step_y
            fw = min(cw, width - fx)
            fh = min(ch, height - fy)
            frames.append(Frame(index=index, x=fx, y=fy, width=fw, height=fh, enabled=True))
            index += 1

    return frames, trimmed_cols, trimmed_rows


def _score_confidence(col_result, row_result, frames, cols, rows, is_single_sprite: bool = False) -> float:
    if not frames or cols == 0 or rows == 0:
        return 0.0

    axis_score = (col_result.score + row_result.score) / 2.0
    axis_score = max(0.0, min(1.0, axis_score))

    total_cells = cols * rows
    fill_ratio = len(frames) / total_cells if total_cells else 0.0
    fill_score = min(1.0, 0.5 + fill_ratio * 0.5)

    grid_score = 1.0 if (cols * rows) > 1 else 0.15

    confidence = 0.55 * axis_score + 0.25 * fill_score + 0.20 * grid_score
    if is_single_sprite and len(frames) > 1:
        # See SINGLE_SPRITE_CONFIDENCE_CAP's docstring: connectivity says
        # this is probably one object, not a grid, but that same signal
        # also fires on real, very densely packed atlases where every
        # frame's content touches its neighbours -- so this caps confidence
        # (guaranteeing the "please verify" warning) instead of overriding
        # the frame count outright, which would risk destroying a correct
        # detection.
        confidence = min(confidence, SINGLE_SPRITE_CONFIDENCE_CAP)
    return max(0.0, min(1.0, confidence))
