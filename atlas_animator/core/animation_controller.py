"""AnimationController: framework-agnostic playback state machine.

Deliberately has no Qt dependency -- a thin UI wrapper (ui/preview_view.py)
drives it with a QTimer and re-renders on every ``on_frame_changed`` call.
This split keeps the state machine fully unit-testable.
"""
from __future__ import annotations

from typing import Callable

MIN_FPS = 1
MAX_FPS = 120
DEFAULT_FPS = 24


class AnimationController:
    def __init__(self, frame_count: int = 0, fps: int = DEFAULT_FPS):
        self._frame_count = frame_count
        self._fps = self._clamp_fps(fps)
        self._current_index = 0
        self._playing = False
        self.on_frame_changed: Callable[[int], None] | None = None
        self.on_play_state_changed: Callable[[bool], None] | None = None

    # -- configuration -----------------------------------------------
    @staticmethod
    def _clamp_fps(fps: int) -> int:
        return max(MIN_FPS, min(MAX_FPS, int(fps)))

    def set_frame_count(self, count: int) -> None:
        self._frame_count = max(0, count)
        if self._current_index >= self._frame_count:
            self._current_index = 0
        self._notify_frame()

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def fps(self) -> int:
        return self._fps

    def set_fps(self, fps: int) -> None:
        self._fps = self._clamp_fps(fps)

    @property
    def frame_duration_ms(self) -> float:
        return 1000.0 / self._fps if self._fps else 0.0

    # -- playback ------------------------------------------------------
    @property
    def current_index(self) -> int:
        return self._current_index

    @property
    def is_playing(self) -> bool:
        return self._playing

    def play(self) -> None:
        if self._frame_count == 0:
            return
        if not self._playing:
            self._playing = True
            if self.on_play_state_changed:
                self.on_play_state_changed(True)

    def pause(self) -> None:
        if self._playing:
            self._playing = False
            if self.on_play_state_changed:
                self.on_play_state_changed(False)

    def toggle_play(self) -> None:
        self.pause() if self._playing else self.play()

    def restart(self) -> None:
        self._current_index = 0
        self._notify_frame()

    def next_frame(self) -> None:
        if self._frame_count == 0:
            return
        self._current_index = (self._current_index + 1) % self._frame_count
        self._notify_frame()

    def previous_frame(self) -> None:
        if self._frame_count == 0:
            return
        self._current_index = (self._current_index - 1) % self._frame_count
        self._notify_frame()

    def goto_frame(self, index: int) -> None:
        if self._frame_count == 0:
            return
        self._current_index = max(0, min(index, self._frame_count - 1))
        self._notify_frame()

    def tick(self) -> None:
        """Advance one frame; intended to be called by a UI timer at
        ``frame_duration_ms`` intervals while playing."""
        if self._playing:
            self.next_frame()

    def _notify_frame(self) -> None:
        if self.on_frame_changed:
            self.on_frame_changed(self._current_index)
