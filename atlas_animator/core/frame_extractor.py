"""FrameExtractor: produces per-frame RGBA crops from a loaded atlas.

Crops are taken lazily/on demand (not all up front) to avoid copying a
giant atlas image repeatedly (spec section 23). Extracted frames always
preserve the original cell bounds -- see spec section 11: sprite content is
never independently re-cropped, so frame-to-frame motion within a cell is
preserved rather than causing the animation to "jump".
"""
from __future__ import annotations

from PIL import Image

from .models import AtlasAnalysis, Frame


class FrameExtractor:
    def __init__(self, atlas_image: Image.Image, analysis: AtlasAnalysis):
        self._atlas_image = atlas_image
        self._analysis = analysis
        self._cache: dict[int, Image.Image] = {}

    def extract(self, frame: Frame) -> Image.Image:
        cached = self._cache.get(frame.index)
        if cached is not None:
            return cached
        crop = self._atlas_image.crop(frame.box)
        self._cache[frame.index] = crop
        return crop

    def extract_all(self) -> list[Image.Image]:
        return [self.extract(f) for f in self._analysis.enabled_frames]

    def clear_cache(self) -> None:
        self._cache.clear()
