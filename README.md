# VRC Atlas Reanimator

Turn a sprite sheet / texture atlas image into an animated GIF. Drop in the
atlas, VRC Atlas Reanimator figures out the individual frames on its own, you
preview the animation, and export -- no manual row/column/frame-size entry
required.

## Download & run

1. Grab `VRCAtlasReanimator.exe` (see Releases, or wherever this was shared with
   you).
2. Double-click it. No installer, no Python, nothing else to set up --
   it's a single self-contained file.

**Windows may show a blue "Windows protected your PC" SmartScreen
screen the first time you run it.** This happens for any small, unsigned
app -- code-signing certificates cost money and aren't practical for a
free indie tool. The app itself is safe; the source code is public and MIT
licensed (see [LICENSE](LICENSE)) if you want to verify that yourself or
build it from source. To continue: click **More info**, then **Run
anyway**. You'll only see this once per version.

## Using it

1. Drag an atlas image (PNG, JPG/JPEG, or WEBP) onto the window, or use
   **Browse Image**.
2. VRC Atlas Reanimator analyzes it automatically and shows the detected frames
   as numbered boxes over the atlas, along with a confidence score.
3. The animation starts previewing right away, looping continuously.
4. Adjust **FPS** (1-120) to change playback speed -- it updates live.
5. Fix anything detection got wrong, if needed (see below).
6. Click **Export GIF**, choose a filename and location, done.

### If detection isn't quite right

Automatic detection is right most of the time, but a few tools are built
in for when it isn't:

- **Drag a red grid line** directly on the atlas preview to nudge a
  boundary -- useful when the grid is close but a row/column is a few
  pixels off. Dragging a shared line reshapes every frame touching it
  together, so rows/columns stay aligned.
- **Detection Sensitivity** slider -- retries detection with a looser or
  stricter threshold for what counts as "content" vs. background.
- **Grid Override** -- type the exact number of columns/rows yourself and
  rebuild the grid from that instead of relying on detection at all.
- **Remove Frame** -- right-click (or use the delete button on) any frame
  in the timeline to drop it from the exported animation without touching
  the source image.

None of these ever modify or overwrite your original atlas file.

### Other features

- **Batch conversion** -- drop or select multiple atlases at once to
  convert all of them to GIFs in one pass.
- **Frame timeline** -- thumbnails of every detected frame; click one to
  jump the preview to it.
- **Load New Atlas** -- swap in a different image without restarting the
  app.

## For developers

Building from source, running the test suite, or packaging your own
`.exe`:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m atlas_animator.main
```

See [build.md](build.md) for packaging into a standalone executable and
[CHANGELOG.md](CHANGELOG.md) for release history.

### Project layout

```
atlas_animator/
  core/       image analysis & export -- no Qt dependency, unit-testable
  ui/         PySide6 widgets -- no image-processing logic
  workers/    background QThreadPool workers wrapping core/ for the UI
  main.py     entry point
assets/       app icon
tests/        pytest suite for core/ (run with `pytest tests/`)
```

### Notable design decisions

- **No scipy.** Frame detection works entirely from column/row occupancy
  profiles, pixel-gradient "seam" energy, and FFT-based autocorrelation for
  period detection -- all pure NumPy. This keeps the dependency list short
  (matters for PyInstaller build size/startup time) and, because detection
  never relies on global connected-component labeling, it naturally avoids
  treating a multi-part sprite (body + separate particles/weapon) as
  multiple frames -- there's no per-object labeling step to mistake for a
  frame boundary in the first place.
- **Two detection pipelines run every time**, and the app automatically
  keeps whichever result reports higher confidence -- one picks the single
  best period per axis independently, the other scores column/row period
  combinations jointly so a strong signal on one axis can resolve genuine
  ambiguity on the other. Neither strictly beats the other on every real
  atlas, and detection speed isn't a concern, so there's no reason to make
  you choose up front.
- **GIF export has a defensive layer** working around a real Pillow
  behavior: the GIF writer silently merges any frame that would encode
  identically to its immediate predecessor (extending the previous frame's
  duration instead of writing a new one). That's a sensible file-size
  optimization in general, but it breaks this app's promise that N detected
  frames become N GIF frames (e.g. a held pose, or two blank trailing
  cells, are still meant to be individually addressable). `gif_exporter.py`
  detects this and nudges one pixel's palette index (imperceptible) to
  keep frame count exact, then double-checks the written file and retries
  via a different encoding path if anything still doesn't match.

## License

MIT -- see [LICENSE](LICENSE). Free to use, modify, and redistribute.
