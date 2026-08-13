"""AtlasLoader: file IO and validation for atlas images.

Keeps image loading isolated so error handling for corrupt/unsupported files
lives in one place (section 24 of the spec).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger("atlas_animator.atlas_loader")

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


class AtlasLoadError(Exception):
    """Raised when an atlas image cannot be opened or is unusable."""


class LoadedAtlas:
    """Holds the original PIL image plus a cached RGBA numpy view.

    The original image is never mutated -- FrameExtractor always crops from
    ``image`` (or ``array``) fresh, satisfying the "never modify the
    imported atlas" requirement (section 10).
    """

    __slots__ = ("path", "image", "array")

    def __init__(self, path: Path, image: Image.Image, array: np.ndarray):
        self.path = path
        self.image = image
        self.array = array

    @property
    def width(self) -> int:
        return self.image.width

    @property
    def height(self) -> int:
        return self.image.height


class AtlasLoader:
    """Loads an atlas image from disk into memory, validating along the way."""

    @staticmethod
    def load(path: str | Path) -> LoadedAtlas:
        path = Path(path)

        if not path.exists():
            raise AtlasLoadError(f"File not found: {path}")

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise AtlasLoadError(
                "Unsupported file type. Supported formats: "
                + ", ".join(sorted(SUPPORTED_EXTENSIONS))
            )

        try:
            image = Image.open(path)
            image.load()  # force full decode now, so corruption surfaces here
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise AtlasLoadError(
                "Unable to open this image. The selected file may be "
                "corrupted or unsupported."
            ) from exc

        if image.width < 2 or image.height < 2:
            raise AtlasLoadError("Image is too small to contain animation frames.")

        # Force RGBA so downstream code can always assume 4 channels, even for
        # source formats (JPEG) that have no alpha channel at all.
        rgba_image = image.convert("RGBA")
        array = np.asarray(rgba_image)

        logger.info(
            "Atlas loaded: %dx%d (%s, original mode=%s)",
            rgba_image.width,
            rgba_image.height,
            path.name,
            image.mode,
        )

        return LoadedAtlas(path=path, image=rgba_image, array=array)
