"""GifExporter: builds an animated GIF from the (possibly reordered /
filtered) frame list.

Handles GIF's 256-color-per-frame limit and binary transparency by
quantizing each frame with Floyd-Steinberg dithering and reserving one
palette index for transparency (spec sections 17-18). All frames are
composited onto a uniform canvas (frame_width x frame_height) so frame
alignment is preserved even if source content varies in extent within its
cell (section 11).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

from PIL import Image, ImageChops, ImageOps

from .frame_extractor import FrameExtractor
from .models import AtlasAnalysis, Frame

ProgressCallback = Callable[[int, int], None]

ALPHA_CUTOFF = 128
MAX_PALETTE_COLORS = 255  # one slot reserved for the transparency index
TRANSPARENT_INDEX = 255


class GifExportError(Exception):
    """Raised when GIF export fails for any reason."""


class GifExporter:
    @staticmethod
    def export(
        atlas_image: Image.Image,
        analysis: AtlasAnalysis,
        output_path: str | Path,
        fps: int,
        frame_order: Sequence[Frame] | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> Path:
        output_path = Path(output_path)
        frames_to_export = list(frame_order) if frame_order is not None else analysis.enabled_frames
        frames_to_export = [f for f in frames_to_export if f.enabled]

        if not frames_to_export:
            raise GifExportError("There are no enabled frames to export.")

        canvas_w = analysis.frame_width
        canvas_h = analysis.frame_height

        extractor = FrameExtractor(atlas_image, analysis)
        duration_ms = max(1, round(1000.0 / max(1, fps)))

        try:
            canvases: list[Image.Image] = []
            total = len(frames_to_export)
            for i, frame in enumerate(frames_to_export):
                crop = extractor.extract(frame)
                canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
                canvas.paste(crop, (0, 0))
                canvases.append(canvas)
                if progress_callback:
                    progress_callback(i + 1, total)

            palette_frames = [_to_palette_frame(c) for c in canvases]

            # Pillow's GIF writer silently merges a frame into the previous
            # one whenever the two encode identically (it treats the
            # "delta" as empty and just extends the prior frame's duration
            # instead), regardless of the disposal/optimize settings.
            # That's a reasonable file-size optimization in general, but it
            # breaks the 1:1 mapping this app promises between detected
            # frames and exported GIF frames -- e.g. a held pose at the
            # start and end of a loop, or two fully-empty trailing cells,
            # are legitimate distinct frames that should still show up
            # individually (so removing/reordering by frame number
            # continues to make sense). This has to be corrected on the
            # final *palette* frames, not the RGBA source: quantization and
            # the alpha-cutoff transparency pass are themselves lossy, so a
            # tiny nudge made beforehand can easily get washed back out by
            # them. Nudge one pixel's palette index (visually imperceptible)
            # whenever a frame would otherwise encode identically to its
            # predecessor.
            _ensure_no_identical_neighbors(palette_frames)
            first, *rest = palette_frames
            first.save(
                output_path,
                format="GIF",
                save_all=True,
                append_images=rest,
                duration=duration_ms,
                loop=0,
                disposal=2,
                transparency=TRANSPARENT_INDEX,
                optimize=False,
            )

            # Verified export: Pillow has a rare GIF-writer edge case where a
            # fully-transparent frame landing last in the sequence gets
            # silently dropped during encoding (observed with an atlas whose
            # trailing detected cell was empty). Reopen and count frames; if
            # anything went missing, fall back to Pillow's built-in RGBA-to-
            # GIF conversion, which does not exhibit the issue, rather than
            # silently shipping a shorter animation than the user asked for.
            written = _count_gif_frames(output_path)
            if written != len(palette_frames):
                first, *rest = canvases
                first.save(
                    output_path,
                    format="GIF",
                    save_all=True,
                    append_images=rest,
                    duration=duration_ms,
                    loop=0,
                    disposal=2,
                    optimize=False,
                )
                written = _count_gif_frames(output_path)
                if written != len(canvases):
                    raise GifExportError(
                        f"GIF export produced {written} frames but "
                        f"{len(canvases)} were expected."
                    )
        except GifExportError:
            raise
        except Exception as exc:  # noqa: BLE001 - surfaced to the UI as a clean message
            raise GifExportError(str(exc)) from exc
        finally:
            extractor.clear_cache()

        return output_path


def _ensure_no_identical_neighbors(palette_frames: list[Image.Image]) -> None:
    for i in range(1, len(palette_frames)):
        if ImageChops.difference(palette_frames[i], palette_frames[i - 1]).getbbox() is None:
            palette_frames[i] = _nudge_palette_frame(palette_frames[i])


def _nudge_palette_frame(frame: Image.Image) -> Image.Image:
    """Return a copy of ``frame`` (a P-mode image) with a single pixel's
    palette index shifted -- invisible to the eye, but enough that it won't
    encode identically to its neighbor. Prefers nudging a pixel that's
    already opaque (a tiny, imperceptible color shift); only falls back to
    creating a single faintly-visible pixel if the entire frame is
    transparent, since there is no other way to make a wholly blank frame
    distinguishable from another wholly blank frame.
    """
    nudged = frame.copy()
    width, height = nudged.size
    pixels = nudged.load()
    for y in range(height):
        for x in range(width):
            index = pixels[x, y]
            if index != TRANSPARENT_INDEX:
                pixels[x, y] = (index + 1) % TRANSPARENT_INDEX
                return nudged
    pixels[0, 0] = 0
    return nudged


def _count_gif_frames(path: Path) -> int:
    try:
        with Image.open(path) as check:
            return check.n_frames
    except Exception:  # noqa: BLE001
        return -1


def _to_palette_frame(rgba_canvas: Image.Image) -> Image.Image:
    alpha = rgba_canvas.split()[-1]
    opaque_mask = alpha.point(lambda a: 255 if a >= ALPHA_CUTOFF else 0)

    rgb = rgba_canvas.convert("RGB")
    quantized = rgb.quantize(
        colors=MAX_PALETTE_COLORS,
        method=Image.MEDIANCUT,
        dither=Image.FLOYDSTEINBERG,
    )

    transparent_mask = ImageOps.invert(opaque_mask)
    quantized.paste(TRANSPARENT_INDEX, mask=transparent_mask)
    return quantized
