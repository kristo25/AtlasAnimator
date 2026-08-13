"""ApplicationUI: top-level window that wires the detection pipeline,
playback engine, and export pipeline to the widgets in this package.

Keeps image-processing logic out of the UI layer entirely (spec section 25)
-- this module only ever calls into atlas_animator.core and the background
workers, never touching pixel data directly itself.
"""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QThreadPool
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QMainWindow,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..core.animation_controller import DEFAULT_FPS
from ..core.frame_detector import FrameDetector
from ..core.frame_extractor import FrameExtractor
from ..core.models import AtlasAnalysis, Frame
from ..workers.analysis_worker import AnalysisWorker
from ..workers.batch_worker import BatchWorker
from ..workers.export_worker import ExportWorker
from ..workers.grid_override_worker import GridOverrideWorker
from ..workers.redetect_worker import RedetectWorker
from .atlas_view import AtlasView
from .batch_dialog import BatchProgressDialog
from .controls_panel import ControlsPanel
from .drop_zone import DropZone, build_image_filter
from .export_dialog import ExportProgressDialog, show_error, show_info, show_warning
from .preview_view import PreviewView
from .timeline_widget import TimelineWidget

logger = logging.getLogger("atlas_animator.ui.main_window")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"VRC Atlas Reanimator v{__version__}")
        self.setAcceptDrops(True)
        self._thread_pool = QThreadPool.globalInstance()

        self._atlas = None  # LoadedAtlas | None
        self._analysis: AtlasAnalysis | None = None
        # The result of automatic detection, kept aside from self._analysis
        # so "Reset" on the grid override can always get back to it exactly
        # -- even after one or more manual overrides have since replaced
        # self._analysis (spec-driven fix: Reset must restore the true
        # original detection, not just re-run a manual grid at the same
        # column/row count, which could land on different offsets/margins).
        self._auto_analysis: AtlasAnalysis | None = None
        self._extractor: FrameExtractor | None = None
        self._frame_order: list[Frame] = []
        # Tracked independently of the controls panel's display, since
        # "Load New Atlas" visually resets the FPS field to the default
        # without touching actual playback -- "Back to current animation"
        # needs the real value to re-sync the display correctly.
        self._current_fps = DEFAULT_FPS

        self._export_progress: ExportProgressDialog | None = None
        self._batch_dialog: BatchProgressDialog | None = None

        # Strong references to in-flight background workers -- see
        # _track_worker's docstring for why this is necessary, not just
        # defensive. Also doubles as a generation counter for redetects:
        # bumped every time a new atlas loads or a redetect is kicked off,
        # so a slow redetect that's since been superseded by a newer one
        # (e.g. from rapidly dragging the Detection Sensitivity slider)
        # can recognize it's stale and skip applying its result instead of
        # clobbering the newer one it lost the race to.
        self._active_workers: list = []
        self._redetect_generation = 0

        self._build_menu()
        self._build_ui()

    def _track_worker(self, worker) -> None:
        """Keep a strong Python reference to ``worker`` for as long as it
        may still be running on a background thread.

        QThreadPool.start() transfers ownership of the *C++* QRunnable to
        the pool, but each worker's own ``.signals`` QObject is created
        with no parent (QRunnable can't parent a QObject the way QWidget
        can) -- its lifetime is governed purely by whatever Python
        references still point to it. Without this, the only Python
        reference was the local ``worker`` variable inside whichever
        method started it, which goes out of scope as soon as that method
        returns -- almost immediately, long before the background thread
        finishes and tries to emit ``finished``/``error`` on it. Under
        light, spaced-out use this usually goes unnoticed (Python's
        refcounting GC doesn't reclaim it -immediately-), but it becomes
        much more likely to bite under rapid, repeated triggering -- e.g.
        dragging the Detection Sensitivity slider, which can start several
        RedetectWorkers in quick succession -- which matches what was
        reported as an intermittent crash tied to interacting with the
        sliders.
        """
        self._active_workers.append(worker)

        def _untrack(*_args) -> None:
            try:
                self._active_workers.remove(worker)
            except ValueError:
                pass

        worker.signals.finished.connect(_untrack)
        if hasattr(worker.signals, "error"):
            worker.signals.error.connect(_untrack)

    # -- construction -----------------------------------------------------
    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")

        open_action = QAction("&Open Atlas...", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._browse_for_atlas)
        file_menu.addAction(open_action)

        batch_action = QAction("&Batch Convert...", self)
        batch_action.setShortcut("Ctrl+Shift+O")
        batch_action.setToolTip(
            "Select multiple atlas images and convert all of them to GIF at once. "
            "Each GIF is saved next to its source image."
        )
        batch_action.triggered.connect(self._browse_for_batch)
        file_menu.addAction(batch_action)

        file_menu.addSeparator()

        export_action = QAction("&Export GIF...", self)
        export_action.setShortcut("Ctrl+E")
        export_action.triggered.connect(self._on_export_clicked)
        file_menu.addAction(export_action)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)

        self._stack = QStackedWidget()
        root_layout.addWidget(self._stack, 1)

        self._drop_zone = DropZone()
        self._drop_zone.files_selected.connect(self._handle_files_selected)
        self._drop_zone.back_clicked.connect(self._on_drop_zone_back)
        self._stack.addWidget(self._drop_zone)

        self._workspace = self._build_workspace()
        self._stack.addWidget(self._workspace)

        self._stack.setCurrentWidget(self._drop_zone)

    def _build_workspace(self) -> QWidget:
        workspace = QWidget()
        layout = QVBoxLayout(workspace)

        splitter = QSplitter()
        self._atlas_view = AtlasView()
        self._atlas_view.frame_clicked.connect(self._on_frame_picked_in_atlas)
        self._atlas_view.frames_adjusted.connect(self._on_frames_adjusted)
        splitter.addWidget(self._atlas_view)

        self._preview = PreviewView()
        self._preview.frame_changed.connect(self._on_preview_frame_changed)
        splitter.addWidget(self._preview)
        splitter.setSizes([640, 640])
        layout.addWidget(splitter, 1)

        self._controls = ControlsPanel()
        self._controls.play_clicked.connect(self._preview.play)
        self._controls.pause_clicked.connect(self._preview.pause)
        self._controls.restart_clicked.connect(self._preview.controller.restart)
        self._controls.next_clicked.connect(self._preview.controller.next_frame)
        self._controls.prev_clicked.connect(self._preview.controller.previous_frame)
        self._controls.fps_changed.connect(self._on_fps_changed)
        self._controls.export_clicked.connect(self._on_export_clicked)
        self._controls.grid_override_requested.connect(self._on_grid_override)
        self._controls.grid_reset_requested.connect(self._on_grid_reset_requested)
        self._controls.load_new_atlas_clicked.connect(self._on_load_new_atlas_clicked)
        self._controls.sensitivity_changed.connect(self._on_sensitivity_changed)
        layout.addWidget(self._controls)

        timeline_row = QVBoxLayout()
        timeline_header = QHBoxLayout()
        timeline_header.addWidget(_section_label("Frames"))
        timeline_header.addStretch(1)
        self._remove_frame_btn = QPushButton("Remove Selected Frame")
        self._remove_frame_btn.setToolTip(
            "Remove the currently selected frame from the animation "
            "(spec section 15). The source atlas is never modified -- "
            "this only edits the frame list. You can also right-click a "
            "frame or press Delete."
        )
        self._remove_frame_btn.setEnabled(False)
        self._remove_frame_btn.clicked.connect(self._on_remove_selected_frame_clicked)
        timeline_header.addWidget(self._remove_frame_btn)
        timeline_row.addLayout(timeline_header)
        self._timeline = TimelineWidget()
        self._timeline.frame_selected.connect(self._preview.controller.goto_frame)
        self._timeline.frame_removed.connect(self._on_frame_removed)
        self._timeline.frames_reordered.connect(self._on_frames_reordered)
        timeline_row.addWidget(self._timeline)
        layout.addLayout(timeline_row)

        return workspace

    # -- drag & drop directly onto the window ------------------------------
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.toLocalFile()]
        if paths:
            self._handle_files_selected(paths)

    def _browse_for_atlas(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open Atlas Image", "", build_image_filter())
        if path:
            self._load_atlas(path)

    def _on_load_new_atlas_clicked(self) -> None:
        """Handle the "Load New Atlas" button: stop playback, reset every
        control back to its defaults (so leftover FPS/detection-method/grid
        override settings from the previous atlas don't silently carry over
        into the next one), then show the same drag-and-drop screen used on
        first launch so switching atlases never requires closing and
        reopening the app. Offers a way back to the current animation in
        case this was clicked by mistake -- see _on_drop_zone_back, which
        re-syncs the controls panel from the still-intact underlying state
        rather than leaving it stuck in its reset/disabled appearance."""
        self._preview.pause()
        self._preview.controller.restart()
        self._remove_frame_btn.setEnabled(False)
        self._controls.reset_to_defaults()
        self._drop_zone.set_can_go_back(self._atlas is not None)
        self._stack.setCurrentWidget(self._drop_zone)

    def _on_drop_zone_back(self) -> None:
        """"Back to current animation": the atlas/analysis/frame list were
        never touched by Load New Atlas's reset, only the controls panel's
        display was -- so restore the panel to match that still-intact
        state instead of leaving it showing "No atlas loaded". This
        includes the FPS display and frame counter, which reset_to_defaults
        changed visually even though the underlying preview kept playing at
        its previous FPS/position the whole time.
        """
        if self._atlas is None or self._analysis is None:
            return
        self._controls.set_stats(self._analysis)
        # The atlas itself is loaded either way, so grid override / snap /
        # detection method should be usable -- only the transport controls
        # and Export depend on whether there's currently anything in
        # self._frame_order to play (it may have been emptied by frame
        # removal before "Load New Atlas" was clicked).
        has_frames = bool(self._frame_order)
        self._controls.set_atlas_loaded(True)
        self._controls.set_playback_enabled(has_frames)
        self._controls.set_fps_display(self._current_fps)
        total = len(self._frame_order)
        current_index = self._preview.controller.current_index if total else 0
        self._controls.set_frame_counter((current_index + 1) if total else 0, total)
        self._remove_frame_btn.setEnabled(has_frames)
        self._stack.setCurrentWidget(self._workspace)

    def _browse_for_batch(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Atlas Images to Convert", "", build_image_filter()
        )
        if paths:
            self._start_batch(paths)

    def _handle_files_selected(self, paths: list[str]) -> None:
        """Entry point shared by the drop zone (browse button + drag-drop)
        and the main window's own drag-drop target. One file loads into the
        normal interactive workspace; several trigger batch conversion.
        """
        if not paths:
            return
        if len(paths) == 1:
            self._load_atlas(paths[0])
        else:
            self._start_batch(paths)

    # -- loading / detection (single atlas, interactive) ---------------------
    def _load_atlas(self, path: str) -> None:
        # A brand new atlas obsoletes any redetect still in flight for the
        # previous one -- bump the generation so a slow, now-irrelevant
        # result can't land after this and briefly show the wrong atlas.
        self._redetect_generation += 1
        worker = AnalysisWorker(
            path,
            sensitivity=self._controls.current_sensitivity(),
        )
        self._track_worker(worker)
        worker.signals.finished.connect(self._on_analysis_finished)
        worker.signals.error.connect(self._on_analysis_error)
        self._thread_pool.start(worker)

    def _on_analysis_error(self, message: str) -> None:
        show_error(self, "Unable to open this image", message)

    def _on_analysis_finished(self, atlas, analysis: AtlasAnalysis, from_override: bool = False) -> None:
        # Automatic reanalysis (spec section 22): fully replace previous state.
        # Wrapped defensively: this runs as a Qt slot, reachable from four
        # different background workers (initial load, grid override, grid
        # reset, detection-method/sensitivity change) -- an exception here
        # must show an error dialog and leave the app usable, not crash the
        # process (spec section 24; also a real stability gap Qt slots
        # have: an uncaught exception inside one can silently take the
        # whole app down instead of just failing the one operation).
        try:
            self._atlas = atlas
            self._analysis = analysis
            if not from_override:
                self._auto_analysis = analysis
            self._extractor = FrameExtractor(atlas.image, analysis)
            self._frame_order = list(analysis.enabled_frames)

            self._atlas_view.set_atlas(atlas.image, analysis)
            self._controls.set_stats(analysis)
            # The atlas is loaded either way, so Grid Override / snap /
            # detection method should stay usable even when zero frames
            # were detected -- that's exactly when the user most needs
            # Grid Override to manually specify a layout. Only the
            # transport controls and Export depend on there actually being
            # frames to play/export.
            self._controls.set_atlas_loaded(True)
            self._controls.set_playback_enabled(bool(self._frame_order))
            self._remove_frame_btn.setEnabled(bool(self._frame_order))
            self._refresh_frame_views()
            self._stack.setCurrentWidget(self._workspace)
        except Exception as exc:  # noqa: BLE001 - never let a bad result crash the app
            logger.exception("Failed to apply detection result")
            show_error(self, "Something went wrong", f"Could not display the detection result:\n{exc}")
            return

        if not self._frame_order:
            # Zero frames is a hard failure worth interrupting for; low-
            # confidence warnings, by contrast, are now conveyed inline via
            # the color-coded Detection Confidence number in set_stats
            # above, so no modal is shown for those.
            show_warning(
                self, "No frames detected",
                "No animation frames could be detected in this image."
            )

    # -- manual grid override --------------------------------------------
    def _on_grid_override(self, columns: int, rows: int) -> None:
        """User-driven correction for when automatic detection gets the
        layout wrong or flags it as uncertain (spec-driven fix requested
        after review: detection has less signal to work with on atlases
        with very few repeated frames). Reuses the exact same completion
        handlers as automatic analysis since GridOverrideWorker emits the
        same (LoadedAtlas, AtlasAnalysis) signal shape.
        """
        if not self._atlas:
            return
        worker = GridOverrideWorker(self._atlas, columns, rows)
        self._track_worker(worker)
        worker.signals.finished.connect(
            lambda atlas, analysis: self._on_analysis_finished(atlas, analysis, from_override=True)
        )
        worker.signals.error.connect(self._on_grid_override_error)
        self._thread_pool.start(worker)

    def _on_grid_override_error(self, message: str) -> None:
        show_error(self, "Invalid grid", message)

    def _on_grid_reset_requested(self) -> None:
        """Grid Override's Reset button: restore the actual originally
        detected analysis (not just re-run a manual grid at the same
        column/row count, which could land on different offsets/margins
        than what detection actually found) and apply it immediately."""
        if self._atlas is None or self._auto_analysis is None:
            return
        self._on_analysis_finished(self._atlas, self._auto_analysis, from_override=False)

    # -- manual boundary-line dragging ------------------------------------
    def _on_frames_adjusted(self, frames: list[Frame]) -> None:
        """The user finished dragging one or more detected grid boundary
        lines in the atlas preview (AtlasView.frames_adjusted) -- a finer-
        grained correction than Grid Override's uniform column/row count,
        for when detection is close but not quite right. Pure geometry, so
        this runs synchronously on the UI thread rather than through a
        background worker like every other detection path -- there's no
        image analysis to do, just rebuilding the AtlasAnalysis from the
        already-computed frame boxes. Counts as an override (from_override=
        True): it must not disturb self._auto_analysis, so Grid Override's
        Reset button still restores the true original automatic detection,
        not the last manually-dragged state.
        """
        if self._atlas is None or self._analysis is None:
            return
        try:
            new_analysis = FrameDetector.apply_manual_frames(self._analysis, frames)
        except Exception as exc:  # noqa: BLE001 - never let a bad drag result crash the app
            logger.exception("Failed to apply manually adjusted frame boundaries")
            show_error(self, "Something went wrong", f"Could not apply the boundary change:\n{exc}")
            return
        self._on_analysis_finished(self._atlas, new_analysis, from_override=True)

    # -- detection sensitivity ----------------------------------------------
    def _on_sensitivity_changed(self, sensitivity: int) -> None:
        """Re-analyze the currently loaded atlas with a different single-
        sprite-vs-atlas sensitivity threshold (see grid_detector's
        SENSITIVITY_* constants). Counts as a fresh automatic detection, so
        it becomes the new baseline for the grid override's Reset button
        too."""
        self._redetect(sensitivity=sensitivity)

    def _redetect(self, sensitivity: int) -> None:
        if self._atlas is None:
            return
        # Dragging the Detection Sensitivity slider can fire this several
        # times in quick succession, each starting its own background
        # worker -- there's no guarantee they finish in the same order they
        # started in. Stamp each with the generation current at the moment
        # it was kicked off, and only apply a result if that's still the
        # newest generation by the time it comes back; an older, slower one
        # that lands after a newer one is stale and must not clobber it.
        self._redetect_generation += 1
        generation = self._redetect_generation
        try:
            worker = RedetectWorker(self._atlas, sensitivity)
            self._track_worker(worker)
            worker.signals.finished.connect(
                lambda atlas, analysis, g=generation: self._on_redetect_finished(atlas, analysis, g)
            )
            worker.signals.error.connect(self._on_redetect_error)
            self._thread_pool.start(worker)
        except Exception as exc:  # noqa: BLE001 - never let a bad sensitivity selection crash the app
            logger.exception("Failed to start re-detection")
            show_error(self, "Detection failed", f"Could not start re-detection:\n{exc}")

    def _on_redetect_finished(self, atlas, analysis: AtlasAnalysis, generation: int) -> None:
        if generation != self._redetect_generation:
            # Superseded by a newer redetect (or a brand new atlas load)
            # that already started/finished -- applying this now would
            # silently revert to a stale result.
            return
        self._on_analysis_finished(atlas, analysis, from_override=False)

    def _on_redetect_error(self, message: str) -> None:
        show_error(self, "Detection failed", message)

    def _refresh_frame_views(self) -> None:
        if not self._extractor:
            return
        images = [self._extractor.extract(f) for f in self._frame_order]
        self._preview.set_frames(images)
        self._current_fps = self._controls.fps_value()
        self._preview.set_fps(self._current_fps)
        self._timeline.set_frames(images, [f.index for f in self._frame_order])
        self._controls.set_frame_counter(1 if images else 0, len(images))

    # -- playback wiring ------------------------------------------------
    def _on_fps_changed(self, fps: int) -> None:
        self._current_fps = fps
        self._preview.set_fps(fps)

    def _on_preview_frame_changed(self, index: int) -> None:
        total = len(self._frame_order)
        self._controls.set_frame_counter((index + 1) if total else 0, total)
        self._timeline.highlight_index(index)
        self._atlas_view.highlight_frame(self._frame_order[index].index if total else -1)

    def _on_frame_picked_in_atlas(self, original_index: int) -> None:
        for display_index, frame in enumerate(self._frame_order):
            if frame.index == original_index:
                self._preview.controller.goto_frame(display_index)
                break

    def _on_remove_selected_frame_clicked(self) -> None:
        """Explicit "Remove Selected Frame" button -- an easier-to-discover
        alternative to the right-click menu / Delete key (spec section 15:
        "Or have a small delete button")."""
        self._timeline.remove_current()

    def _on_frame_removed(self, display_index: int) -> None:
        if 0 <= display_index < len(self._frame_order):
            del self._frame_order[display_index]
            has_frames = bool(self._frame_order)
            self._remove_frame_btn.setEnabled(has_frames)
            # Grid override / detection method stay enabled even if this
            # emptied the list entirely -- Reset is the recovery path, and
            # disabling it too would strand the user with no way back
            # short of reloading the atlas.
            self._controls.set_playback_enabled(has_frames)
            self._refresh_frame_views()

    def _on_frames_reordered(self, original_indices: list[int]) -> None:
        if not self._analysis:
            return
        by_index = {f.index: f for f in self._analysis.frames}
        self._frame_order = [by_index[i] for i in original_indices if i in by_index]
        self._refresh_frame_views()

    # -- export: single atlas, interactive ---------------------------------
    def _on_export_clicked(self) -> None:
        if not (self._analysis and self._atlas and self._frame_order):
            show_warning(self, "Nothing to export", "Load an atlas with at least one frame first.")
            return

        # Default the save dialog to the atlas's own folder with a matching
        # filename, rather than Qt's last-used directory -- the exported GIF
        # belongs next to the atlas it came from by default.
        default_path = str(Path(self._atlas.path).with_suffix(".gif"))
        path, _ = QFileDialog.getSaveFileName(self, "Export GIF", default_path, "GIF Image (*.gif)")
        if not path:
            return
        if not path.lower().endswith(".gif"):
            path += ".gif"

        self._export_progress = ExportProgressDialog(len(self._frame_order), self)
        self._export_progress.show()

        worker = ExportWorker(
            self._atlas.image,
            self._analysis,
            path,
            self._controls.fps_value(),
            frame_order=self._frame_order,
        )
        self._track_worker(worker)
        worker.signals.progress.connect(self._on_export_progress)
        worker.signals.finished.connect(self._on_export_finished)
        worker.signals.error.connect(self._on_export_error)
        self._thread_pool.start(worker)

    def _on_export_progress(self, current: int, total: int) -> None:
        if self._export_progress:
            self._export_progress.update_progress(current, total)

    def _on_export_finished(self, output_path: str) -> None:
        if self._export_progress:
            self._export_progress.close()
            self._export_progress = None
        show_info(self, "Export complete", f"GIF exported to:\n{output_path}")

    def _on_export_error(self, message: str) -> None:
        if self._export_progress:
            self._export_progress.close()
            self._export_progress = None
        show_error(self, "GIF export failed", f"Reason:\n{message}")

    # -- export: batch, multiple atlases -----------------------------------
    def _start_batch(self, paths: list[str]) -> None:
        """Convert several atlases in one pass. Each GIF is written next to
        its source atlas automatically (no per-file save dialog -- with N
        files that would just be N clicks of tedium); a summary dialog shows
        what happened to each one.
        """
        fps = self._controls.fps_value()
        sensitivity = self._controls.current_sensitivity()

        self._batch_dialog = BatchProgressDialog(len(paths), self)

        worker = BatchWorker(paths, fps, sensitivity=sensitivity)
        self._track_worker(worker)
        worker.signals.file_started.connect(self._batch_dialog.on_file_started)
        worker.signals.export_progress.connect(self._batch_dialog.on_export_progress)
        worker.signals.finished.connect(self._batch_dialog.on_finished)
        self._thread_pool.start(worker)

        self._batch_dialog.exec()
        self._batch_dialog = None


def _section_label(text: str):
    from PySide6.QtWidgets import QLabel

    label = QLabel(text)
    label.setStyleSheet("font-weight: bold; margin-top: 4px;")
    return label
