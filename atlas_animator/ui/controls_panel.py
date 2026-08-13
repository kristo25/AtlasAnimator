"""ControlsPanel: detection stats, FPS control, grid override, transport
buttons, and the export action (spec sections 7, 12, 13, 21)."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core.animation_controller import DEFAULT_FPS, MAX_FPS, MIN_FPS
from ..core.frame_detector import (
    DEFAULT_SENSITIVITY,
    SENSITIVITY_MAX,
    SENSITIVITY_MIN,
)
from ..core.models import AtlasAnalysis

GRID_SLIDER_MAX = 100  # slider caps here; the spinbox next to it allows higher
GRID_SPIN_MAX = 4096
GRID_SNAP_STEP = 5

# Detection Confidence is shown as a colored number instead of a popup
# dialog (a modal on every load/redetect was disruptive) -- these three
# tiers give an at-a-glance read on how much to trust the result without
# interrupting anything. The amber/red boundary deliberately matches
# grid_detector's own LOW_CONFIDENCE_THRESHOLD (0.6), so "red" lines up
# exactly with when detection would also carry an uncertainty warning.
CONFIDENCE_HIGH_THRESHOLD = 0.8
CONFIDENCE_LOW_THRESHOLD = 0.6
CONFIDENCE_HIGH_COLOR = "#3ddc84"
CONFIDENCE_MEDIUM_COLOR = "#e0a020"
CONFIDENCE_LOW_COLOR = "#e05050"


class ControlsPanel(QWidget):
    play_clicked = Signal()
    pause_clicked = Signal()
    restart_clicked = Signal()
    next_clicked = Signal()
    prev_clicked = Signal()
    fps_changed = Signal(int)
    export_clicked = Signal()
    grid_override_requested = Signal(int, int)  # columns, rows
    grid_reset_requested = Signal()
    load_new_atlas_clicked = Signal()
    sensitivity_changed = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        self._stats_label = QLabel("No atlas loaded.")
        self._stats_label.setWordWrap(True)
        self._stats_label.setStyleSheet("font-family: monospace;")
        layout.addWidget(self._stats_label)

        self._warning_label = QLabel("")
        self._warning_label.setWordWrap(True)
        self._warning_label.setStyleSheet("color: #e0a020; font-weight: bold;")
        self._warning_label.hide()
        layout.addWidget(self._warning_label)

        atlas_row = QHBoxLayout()
        self._load_new_atlas_btn = QPushButton("Load New Atlas...")
        self._load_new_atlas_btn.setToolTip(
            "Open a different atlas image -- replaces the one currently loaded "
            "without restarting the app. You can also just drag a new file "
            "anywhere onto this window."
        )
        self._load_new_atlas_btn.clicked.connect(self.load_new_atlas_clicked.emit)
        atlas_row.addWidget(self._load_new_atlas_btn)
        atlas_row.addStretch(1)
        layout.addLayout(atlas_row)

        # -- Sliders (Detection Sensitivity, Grid Override, FPS) -------------
        # All in one grid so every slider shares the same label column width
        # and stretches to the same length (col 1 is the only stretchy
        # column) -- rows that don't need a trailing widget (Columns, Rows)
        # simply leave columns 3/4 empty rather than needing their own
        # layout with different proportions.
        sliders_grid = QGridLayout()
        sliders_grid.setColumnStretch(1, 1)
        grid_row = 0

        # Detection sensitivity
        self._sensitivity_slider = QSlider(Qt.Horizontal)
        self._sensitivity_slider.setRange(SENSITIVITY_MIN, SENSITIVITY_MAX)
        self._sensitivity_slider.setValue(DEFAULT_SENSITIVITY)
        self._sensitivity_spin = QSpinBox()
        self._sensitivity_spin.setRange(SENSITIVITY_MIN, SENSITIVITY_MAX)
        self._sensitivity_spin.setValue(DEFAULT_SENSITIVITY)
        self._sensitivity_reset_btn = QPushButton("Reset")
        self._sensitivity_reset_btn.setToolTip(f"Reset to the default sensitivity ({DEFAULT_SENSITIVITY}).")
        self._sensitivity_reset_btn.clicked.connect(self._on_sensitivity_reset_clicked)
        self._add_slider_row(
            sliders_grid, grid_row, "Detection Sensitivity:",
            self._sensitivity_slider, self._sensitivity_spin, reset_btn=self._sensitivity_reset_btn,
        )
        grid_row += 1
        sensitivity_tip = (
            "Controls how aggressively a single, non-atlas image gets "
            "auto-corrected to 1 frame instead of being split into several. "
            "Higher = more aggressive about collapsing likely single images "
            "(safer against false multi-frame results, but can misfire on "
            "real atlases with very few frames of uneven size). Lower = "
            "trusts the detected grid more, which helps rare atlases like "
            "that but raises the risk of a single image being split up. "
            f"Default is {DEFAULT_SENSITIVITY}. Changing this re-analyzes "
            "the current atlas once you release the slider or press Enter."
        )
        self._sensitivity_slider.setToolTip(sensitivity_tip)
        self._sensitivity_spin.setToolTip(sensitivity_tip)
        self._connect_slider_spin(self._sensitivity_slider, self._sensitivity_spin, snap=False)
        self._sensitivity_slider.sliderReleased.connect(self._on_sensitivity_committed)
        self._sensitivity_spin.editingFinished.connect(self._on_sensitivity_committed)

        # -- Grid override -------------------------------------------------
        header = QLabel("Grid Override (use if detection looks wrong):")
        sliders_grid.addWidget(header, grid_row, 0, 1, 5)
        grid_row += 1

        self._override_cols_slider = QSlider(Qt.Horizontal)
        self._override_cols_slider.setRange(1, GRID_SLIDER_MAX)
        self._override_cols_spin = QSpinBox()
        self._override_cols_spin.setRange(1, GRID_SPIN_MAX)
        self._add_slider_row(sliders_grid, grid_row, "Columns:", self._override_cols_slider, self._override_cols_spin)
        grid_row += 1

        self._override_rows_slider = QSlider(Qt.Horizontal)
        self._override_rows_slider.setRange(1, GRID_SLIDER_MAX)
        self._override_rows_spin = QSpinBox()
        self._override_rows_spin.setRange(1, GRID_SPIN_MAX)
        self._snap_checkbox = QCheckBox(f"Snap to {GRID_SNAP_STEP}")
        self._snap_checkbox.setToolTip(
            f"While dragging the sliders, only stop on multiples of {GRID_SNAP_STEP}. "
            "Typed values are never snapped."
        )
        self._override_reset_btn = QPushButton("Reset")
        self._override_reset_btn.setToolTip(
            "Revert to the originally detected grid and re-apply it immediately."
        )
        self._override_reset_btn.clicked.connect(self.grid_reset_requested.emit)
        # Reset button sits in column 3 (reset_btn=) so it lines up exactly
        # under the Detection Sensitivity and FPS Reset buttons above/below
        # it, instead of being off in its own right-aligned row. The Snap
        # checkbox rides along in column 4, the same slot FPS uses for its
        # duration label.
        self._add_slider_row(
            sliders_grid, grid_row, "Rows:", self._override_rows_slider, self._override_rows_spin,
            reset_btn=self._override_reset_btn, extra=self._snap_checkbox,
        )
        grid_row += 1

        self._connect_slider_spin(self._override_cols_slider, self._override_cols_spin)
        self._connect_slider_spin(self._override_rows_slider, self._override_rows_spin)
        # Auto-apply once the user finishes changing either value (slider
        # release or the spinbox losing focus/Enter) rather than requiring
        # a separate "Apply" click -- mirrors Detection Sensitivity's
        # committed-on-release pattern, so a grid rebuild only runs once
        # per change instead of on every drag tick.
        self._override_cols_slider.sliderReleased.connect(self._on_grid_override_committed)
        self._override_cols_spin.editingFinished.connect(self._on_grid_override_committed)
        self._override_rows_slider.sliderReleased.connect(self._on_grid_override_committed)
        self._override_rows_spin.editingFinished.connect(self._on_grid_override_committed)

        # -- FPS -------------------------------------------------------------
        self._fps_slider = QSlider(Qt.Horizontal)
        self._fps_slider.setRange(MIN_FPS, MAX_FPS)
        self._fps_slider.setValue(DEFAULT_FPS)
        self._fps_spin = QSpinBox()
        self._fps_spin.setRange(MIN_FPS, MAX_FPS)
        self._fps_spin.setValue(DEFAULT_FPS)
        self._fps_reset_btn = QPushButton("Reset")
        self._fps_reset_btn.setToolTip(f"Reset to the default {DEFAULT_FPS} FPS.")
        self._fps_reset_btn.clicked.connect(self._on_fps_reset_clicked)
        self._duration_label = QLabel()
        self._add_slider_row(
            sliders_grid, grid_row, "Animation Speed FPS:",
            self._fps_slider, self._fps_spin, reset_btn=self._fps_reset_btn, extra=self._duration_label,
        )
        grid_row += 1

        layout.addLayout(sliders_grid)

        self._connect_slider_spin(self._fps_slider, self._fps_spin, snap=False)
        self._fps_slider.valueChanged.connect(self._on_fps_value_changed)
        self._update_duration_label(DEFAULT_FPS)

        self._frame_counter_label = QLabel("Current Frame: 0 / 0")
        layout.addWidget(self._frame_counter_label)

        transport = QHBoxLayout()
        self._restart_btn = QPushButton("Restart")
        self._prev_btn = QPushButton("< Prev")
        self._play_btn = QPushButton("Play")
        self._pause_btn = QPushButton("Pause")
        self._next_btn = QPushButton("Next >")
        for button, signal in (
            (self._restart_btn, self.restart_clicked),
            (self._prev_btn, self.prev_clicked),
            (self._play_btn, self.play_clicked),
            (self._pause_btn, self.pause_clicked),
            (self._next_btn, self.next_clicked),
        ):
            button.clicked.connect(signal.emit)
            transport.addWidget(button)
        layout.addLayout(transport)

        self._export_btn = QPushButton("Export GIF")
        self._export_btn.setStyleSheet("font-weight: bold; padding: 6px;")
        self._export_btn.clicked.connect(self.export_clicked.emit)
        layout.addWidget(self._export_btn)

        self.set_atlas_loaded(False)

    # -- slider/spinbox plumbing --------------------------------------------
    @staticmethod
    def _add_slider_row(
        grid: QGridLayout,
        row: int,
        label_text: str,
        slider: QSlider,
        spin: QSpinBox,
        reset_btn: QPushButton | None = None,
        extra: QWidget | None = None,
    ) -> None:
        """Place one label/slider/spin row into the shared sliders grid.
        Every row uses the same four columns (label, slider, spin, reset),
        so column 1 -- the only stretchy one -- ends up the same width for
        every slider regardless of how long its label text is, which is
        what actually makes the sliders line up and read as the same
        length; a per-row QHBoxLayout can't do this since each one sizes
        its own label independently. ``reset_btn``/``extra`` are optional
        since not every row has a trailing button or label (Columns/Rows
        share one Reset below both, rather than each getting their own).
        """
        grid.addWidget(QLabel(label_text), row, 0)
        grid.addWidget(slider, row, 1)
        grid.addWidget(spin, row, 2)
        if reset_btn is not None:
            grid.addWidget(reset_btn, row, 3)
        if extra is not None:
            grid.addWidget(extra, row, 4)

    def _connect_slider_spin(self, slider: QSlider, spin: QSpinBox, snap: bool = True) -> None:
        """Keep a slider and a spinbox mirroring the same value. The spinbox
        is authoritative -- its range can exceed the slider's, so typing a
        value beyond the slider's max is preserved even though the slider
        visually pins at its own max. Snapping (if enabled and the "Snap to
        5" box is checked) only rounds values that came from dragging the
        slider; typed values are always exact.
        """
        state = {"updating": False}

        def on_slider_changed(value: int) -> None:
            if state["updating"]:
                return
            state["updating"] = True
            v = value
            if snap and self._snap_checkbox.isChecked():
                v = int(round(v / GRID_SNAP_STEP) * GRID_SNAP_STEP)
                v = max(slider.minimum(), min(slider.maximum(), v))
                if v != value:
                    slider.setValue(v)
            spin.setValue(v)
            state["updating"] = False

        def on_spin_changed(value: int) -> None:
            if state["updating"]:
                return
            state["updating"] = True
            clamped = max(slider.minimum(), min(slider.maximum(), value))
            slider.setValue(clamped)
            state["updating"] = False

        slider.valueChanged.connect(on_slider_changed)
        spin.valueChanged.connect(on_spin_changed)

    @staticmethod
    def _seed_pair(slider: QSlider, spin: QSpinBox, value: int) -> None:
        """Set both widgets to ``value`` without going through the normal
        sync/apply signal chain -- used when populating fields from a fresh
        detection result or reverting to one, not when the user is actively
        changing the value."""
        value = max(spin.minimum(), value)
        slider.blockSignals(True)
        spin.blockSignals(True)
        spin.setValue(value)
        slider.setValue(max(slider.minimum(), min(slider.maximum(), value)))
        slider.blockSignals(False)
        spin.blockSignals(False)

    # -- detection sensitivity -------------------------------------------
    def _on_sensitivity_committed(self) -> None:
        self.sensitivity_changed.emit(self._sensitivity_spin.value())

    def _on_sensitivity_reset_clicked(self) -> None:
        self._sensitivity_slider.setValue(DEFAULT_SENSITIVITY)
        self._on_sensitivity_committed()

    def current_sensitivity(self) -> int:
        return self._sensitivity_spin.value()

    # -- grid override -------------------------------------------------------
    def _on_grid_override_committed(self) -> None:
        """Fires once the user finishes changing either Columns or Rows
        (slider release, or the spinbox losing focus/Enter) -- rebuilds the
        frame grid immediately with no separate "Apply" step. Reads both
        spin values every time (not just the one that changed) since a
        rebuild always needs the full column/row pair regardless of which
        control triggered it."""
        self.grid_override_requested.emit(
            self._override_cols_spin.value(), self._override_rows_spin.value()
        )

    # -- FPS -------------------------------------------------------------
    def _on_fps_reset_clicked(self) -> None:
        # Go through the slider (not _seed_pair) so the reset actually takes
        # effect immediately, the same as if the user had dragged it there.
        self._fps_slider.setValue(DEFAULT_FPS)

    def _on_fps_value_changed(self, value: int) -> None:
        self._update_duration_label(value)
        self.fps_changed.emit(value)

    def _update_duration_label(self, fps: int) -> None:
        ms = 1000.0 / fps if fps else 0.0
        self._duration_label.setText(f"({ms:.2f} ms / frame)")

    def set_frame_counter(self, current: int, total: int) -> None:
        self._frame_counter_label.setText(f"Current Frame: {current} / {total}")

    def set_stats(self, analysis: AtlasAnalysis) -> None:
        """Update the displayed stats and the override fields to reflect
        the currently active analysis (whether it came from automatic
        detection or a manual override that's since been applied).

        Detection Confidence used to also trigger a modal "Detection
        uncertain" popup on every load/redetect -- disruptive, especially
        once redetects can fire from dragging a slider. Replaced with just
        coloring the percentage number itself (green/amber/red, see the
        CONFIDENCE_* constants): still an at-a-glance signal for how much
        to trust the result, without interrupting anything. Everything
        else in the stats stays the label's normal color -- only the
        number changes.
        """
        confidence = analysis.detection_confidence
        if confidence >= CONFIDENCE_HIGH_THRESHOLD:
            confidence_color = CONFIDENCE_HIGH_COLOR
        elif confidence >= CONFIDENCE_LOW_THRESHOLD:
            confidence_color = CONFIDENCE_MEDIUM_COLOR
        else:
            confidence_color = CONFIDENCE_LOW_COLOR
        html = (
            f"Frames: {analysis.frame_count}<br>"
            f"Layout: {analysis.columns} x {analysis.rows}<br>"
            f"Frame Size: {analysis.frame_width} x {analysis.frame_height}<br>"
            f"Detection Confidence: "
            f"<span style='color:{confidence_color};'>{confidence * 100:.0f}%</span>"
        )
        self._stats_label.setTextFormat(Qt.RichText)
        self._stats_label.setText(html)
        if analysis.warnings:
            self._warning_label.setText("Warning:\n" + "\n".join(analysis.warnings))
            self._warning_label.show()
        else:
            self._warning_label.hide()

        # Seed the override fields with the currently active layout so a
        # change that gets immediately reverted is a no-op.
        self._seed_pair(self._override_cols_slider, self._override_cols_spin, max(1, analysis.columns))
        self._seed_pair(self._override_rows_slider, self._override_rows_spin, max(1, analysis.rows))

    def reset_to_defaults(self) -> None:
        """Restore every control to its default state -- used by "Load New
        Atlas" so leftover settings from the previous atlas (FPS, grid
        override values, snap) don't carry over into the next session.
        Signals are blocked while doing this so it can't accidentally kick
        off a redundant re-detection or export-affecting side effect on the
        atlas being left behind.
        """
        self._stats_label.setText("No atlas loaded.")
        self._warning_label.hide()

        self._sensitivity_slider.blockSignals(True)
        self._sensitivity_spin.blockSignals(True)
        self._sensitivity_slider.setValue(DEFAULT_SENSITIVITY)
        self._sensitivity_spin.setValue(DEFAULT_SENSITIVITY)
        self._sensitivity_slider.blockSignals(False)
        self._sensitivity_spin.blockSignals(False)

        self._snap_checkbox.setChecked(False)
        self._seed_pair(self._override_cols_slider, self._override_cols_spin, 1)
        self._seed_pair(self._override_rows_slider, self._override_rows_spin, 1)

        self._fps_slider.blockSignals(True)
        self._fps_spin.blockSignals(True)
        self._fps_slider.setValue(DEFAULT_FPS)
        self._fps_spin.setValue(DEFAULT_FPS)
        self._fps_slider.blockSignals(False)
        self._fps_spin.blockSignals(False)
        self._update_duration_label(DEFAULT_FPS)

        self._frame_counter_label.setText("Current Frame: 0 / 0")
        self.set_atlas_loaded(False)

    def set_atlas_loaded(self, loaded: bool) -> None:
        self.set_playback_enabled(loaded)
        for widget in (
            self._override_cols_slider,
            self._override_cols_spin,
            self._override_rows_slider,
            self._override_rows_spin,
            self._override_reset_btn,
            self._snap_checkbox,
            self._sensitivity_slider,
            self._sensitivity_spin,
            self._sensitivity_reset_btn,
        ):
            widget.setEnabled(loaded)

    def set_playback_enabled(self, enabled: bool) -> None:
        """Enable/disable just the transport controls and Export -- kept
        separate from the grid-override controls so that removing every
        frame from an otherwise-still-loaded atlas (spec section 15) can
        gray out "there's nothing to play/export" without also disabling
        the Grid Override Reset button, which is exactly how the user would
        recover the removed frames."""
        for widget in (
            self._restart_btn,
            self._prev_btn,
            self._play_btn,
            self._pause_btn,
            self._next_btn,
            self._export_btn,
        ):
            widget.setEnabled(enabled)

    def fps_value(self) -> int:
        return self._fps_spin.value()

    def set_fps_display(self, fps: int) -> None:
        """Re-sync the FPS slider/spinbox/duration label to an externally
        known value without emitting fps_changed -- used when returning
        from the "Load New Atlas" drop-zone screen via "Back to current
        animation", where reset_to_defaults() already reset the *display*
        to DEFAULT_FPS but the actual preview underneath was never touched
        and is still playing at whatever FPS it had before."""
        self._fps_slider.blockSignals(True)
        self._fps_spin.blockSignals(True)
        self._fps_slider.setValue(max(self._fps_slider.minimum(), min(self._fps_slider.maximum(), fps)))
        self._fps_spin.setValue(fps)
        self._fps_slider.blockSignals(False)
        self._fps_spin.blockSignals(False)
        self._update_duration_label(fps)
