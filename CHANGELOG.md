# Changelog

## 1.0.0 - 2026-08-13

First public release.

- Automatic sprite atlas frame detection (transparency-based and grid-pattern-based, run together, best result kept automatically).
- Detection confidence scoring with an in-app warning when a layout is uncertain.
- Draggable grid-line correction directly on the atlas preview, for fixing a close-but-not-quite auto-detected boundary without redoing the whole grid.
- Manual grid override (explicit rows/columns) as a fallback when automatic detection gets the layout wrong.
- Detection sensitivity control.
- Real-time animation preview with play/pause/restart/step and adjustable FPS (1-120).
- Frame timeline with thumbnails, click-to-jump, and per-frame remove/disable.
- Animated GIF export with progress reporting, alpha-aware quantization, and infinite looping by default.
- Batch conversion (multiple atlases to multiple GIFs in one pass).
- App icon and Windows version metadata.
