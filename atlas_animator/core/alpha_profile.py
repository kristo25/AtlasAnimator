"""Low-level occupancy / signal-extraction helpers used by GridDetector.

Everything here is pure NumPy so it stays fast on large atlases and is easy
to unit test in isolation from Qt.
"""
from __future__ import annotations

import numpy as np

ALPHA_THRESHOLD_DEFAULT = 12
COLOR_TOLERANCE_DEFAULT = 22
BORDER_SAMPLE_WIDTH = 3


def has_alpha_variation(alpha: np.ndarray) -> bool:
    """True if the alpha channel actually carries transparency information.

    A fully-opaque (alpha == 255 everywhere) or fully-transparent image
    provides no usable signal, so callers should fall back to background
    color detection in that case (section 6 of the spec).
    """
    lo = int(alpha.min())
    hi = int(alpha.max())
    return lo < 250 and hi > 5 and lo != hi


def occupancy_from_alpha(alpha: np.ndarray, threshold: int = ALPHA_THRESHOLD_DEFAULT) -> np.ndarray:
    return alpha > threshold


def estimate_background_color(rgb: np.ndarray, border: int = BORDER_SAMPLE_WIDTH) -> np.ndarray:
    """Estimate a background color from the outer ring of the image.

    Uses the per-channel median over the border pixels, which is robust to a
    few corner pixels belonging to sprite content rather than background.
    """
    h, w, _ = rgb.shape
    border = max(1, min(border, h // 2, w // 2))
    top = rgb[:border, :, :].reshape(-1, 3)
    bottom = rgb[h - border:, :, :].reshape(-1, 3)
    left = rgb[:, :border, :].reshape(-1, 3)
    right = rgb[:, w - border:, :].reshape(-1, 3)
    ring = np.concatenate([top, bottom, left, right], axis=0)
    return np.median(ring, axis=0)


def occupancy_from_color(
    rgb: np.ndarray, bg_color: np.ndarray, tolerance: int = COLOR_TOLERANCE_DEFAULT
) -> np.ndarray:
    diff = np.abs(rgb.astype(np.int16) - bg_color.astype(np.int16))
    dist = diff.max(axis=2)
    return dist > tolerance


def mask_informativeness(mask: np.ndarray) -> float:
    """Rough measure of how much grid structure a mask's density profiles
    carry. Used to decide how much weight to give a candidate occupancy
    mask when merging evidence signals.
    """
    col_density = mask.mean(axis=0)
    row_density = mask.mean(axis=1)
    return float(col_density.std() + row_density.std())


def density_profiles(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (column_density, row_density) -- fraction occupied per column/row."""
    col_density = mask.mean(axis=0).astype(np.float64)
    row_density = mask.mean(axis=1).astype(np.float64)
    return col_density, row_density


def normalize(signal: np.ndarray) -> np.ndarray:
    if signal.size == 0:
        return signal
    lo = float(signal.min())
    hi = float(signal.max())
    span = hi - lo
    if span < 1e-9:
        return np.zeros_like(signal, dtype=np.float64)
    return (signal.astype(np.float64) - lo) / span


def gradient_energy(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (col_edge_energy, row_edge_energy): average absolute color
    gradient magnitude along each axis. Reveals frame seams even when there
    is no transparency or background-color gutter at all (e.g. a densely
    packed, fully opaque atlas) -- see plan section on edge/gradient
    detection for non-transparent atlases.
    """
    arr = rgb.astype(np.float32)
    gx = np.abs(np.diff(arr, axis=1)).sum(axis=2)  # H x (W-1)
    gy = np.abs(np.diff(arr, axis=0)).sum(axis=2)  # (H-1) x W
    col_edge = gx.mean(axis=0)
    row_edge = gy.mean(axis=1)
    # pad by one to align indices with the original width/height (edge at
    # position i represents the seam between column i-1 and column i)
    col_edge = np.concatenate([[col_edge[0]], col_edge])
    row_edge = np.concatenate([[row_edge[0]], row_edge])
    return col_edge, row_edge
