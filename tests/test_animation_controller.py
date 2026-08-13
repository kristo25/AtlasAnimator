"""AnimationController is pure Python (no Qt), so it's tested directly."""
from __future__ import annotations

from atlas_animator.core.animation_controller import AnimationController


def test_play_pause_and_tick():
    events = []
    controller = AnimationController(frame_count=4, fps=10)
    controller.on_frame_changed = lambda i: events.append(i)

    assert not controller.is_playing
    controller.play()
    assert controller.is_playing

    controller.tick()
    controller.tick()
    controller.tick()
    controller.tick()  # wraps back to 0
    assert events == [1, 2, 3, 0]

    controller.pause()
    assert not controller.is_playing
    controller.tick()  # no-op while paused
    assert events == [1, 2, 3, 0]


def test_fps_clamped_to_valid_range():
    controller = AnimationController(frame_count=1, fps=999)
    assert controller.fps == 120
    controller.set_fps(0)
    assert controller.fps == 1


def test_navigation_wraps():
    controller = AnimationController(frame_count=3)
    controller.goto_frame(2)
    controller.next_frame()
    assert controller.current_index == 0
    controller.previous_frame()
    assert controller.current_index == 2
