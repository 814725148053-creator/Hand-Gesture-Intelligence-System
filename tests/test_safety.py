"""Unit tests for the SafetyController state machine."""

from __future__ import annotations

import pytest

from gesture_system.actions import create_default_registry
from gesture_system.models import UNKNOWN_GESTURE, BindingConfig, SafetyConfig, SystemMode
from gesture_system.safety import SafetyController


def _make_controller(dry_run: bool = True) -> SafetyController:
    reg = create_default_registry()
    safety_cfg = SafetyConfig(
        enabled_on_start=True,
        dry_run=dry_run,
        stability_frames=3,
        stability_window=4,
        stability_ratio=0.75,
        release_frames=2,
        global_cooldown_seconds=0.5,
        confirm_gesture="thumbs_up",
        cancel_gesture="open_palm",
        confirm_delay_seconds=0.4,
        confirm_hold_seconds=0.5,
        cancel_hold_seconds=0.3,
        confirm_timeout_seconds=5.0,
        pause_gesture="ok_sign",
        pause_hold_seconds=0.6,
    )
    bindings = {
        "peace": BindingConfig(gesture="peace", action="show_desktop", hold_seconds=0.5, cooldown_seconds=0.5),
        "thumbs_up": BindingConfig(gesture="thumbs_up", action="media_play_pause", hold_seconds=0.5, cooldown_seconds=0.5),
        "pointing_up": BindingConfig(
            gesture="pointing_up",
            action="volume_up",
            hold_seconds=0.3,
            cooldown_seconds=0.1,
            repeatable=True,
            repeat_interval_seconds=0.2,
        ),
        "fist": BindingConfig(
            gesture="fist",
            action="close_active_app",
            hold_seconds=0.6,
            cooldown_seconds=1.0,
            requires_confirmation=True,
        ),
    }
    return SafetyController(safety_cfg, bindings, reg)


def _feed(ctrl: SafetyController, gesture: str, start_t: float, step_dt: float, count: int):
    decision = None
    t = start_t
    for _ in range(count):
        decision = ctrl.update(gesture, t)
        t += step_dt
    return decision, t


def test_noise_filtered_by_stability_window() -> None:
    ctrl = _make_controller()
    d = ctrl.update("peace", 0.0)
    assert d.stable_gesture == UNKNOWN_GESTURE
    d = ctrl.update("UNKNOWN", 0.1)
    assert d.stable_gesture == UNKNOWN_GESTURE
    d = ctrl.update("peace", 0.2)
    assert d.stable_gesture == UNKNOWN_GESTURE
    assert d.execute_binding is None


def test_discrete_gesture_latches_until_released() -> None:
    ctrl = _make_controller()
    # Stabilize and hold peace long enough to trigger exactly once
    t = 0.0
    triggered = False
    for _ in range(10):
        d = ctrl.update("peace", t)
        t += 0.2
        if d.execute_binding is not None:
            triggered = True
            break
    assert triggered

    # Continuing to hold must NOT re-trigger
    for _ in range(10):
        d = ctrl.update("peace", t)
        t += 0.2
        assert d.execute_binding is None

    # Release and hold again -> allowed after cooldown
    _, t = _feed(ctrl, UNKNOWN_GESTURE, t, 0.2, 4)
    t += 1.0
    fired_again = False
    for _ in range(10):
        d = ctrl.update("peace", t)
        t += 0.2
        if d.execute_binding is not None:
            fired_again = True
            break
    assert fired_again


def test_destructive_action_requires_confirmation_and_latches_confirm() -> None:
    ctrl = _make_controller()
    t = 0.0
    # Hold fist to enter ARMED (never executes directly!)
    armed = False
    for _ in range(10):
        d = ctrl.update("fist", t)
        t += 0.15
        assert d.execute_binding is None
        if d.mode == SystemMode.ARMED:
            armed = True
            break
    assert armed

    # Release arming gesture & wait past confirm_delay_seconds
    _, t = _feed(ctrl, UNKNOWN_GESTURE, t + 0.5, 0.1, 4)

    # Hold thumbs_up to confirm
    executed_action = None
    for _ in range(10):
        d = ctrl.update("thumbs_up", t)
        t += 0.15
        if d.execute_binding is not None:
            executed_action = d.execute_binding.action
            break
    assert executed_action == "close_active_app"
    assert ctrl.mode == SystemMode.ACTIVE

    # Keeping thumbs_up raised MUST NOT double-fire media_play_pause
    for _ in range(10):
        d = ctrl.update("thumbs_up", t)
        t += 0.2
        assert d.execute_binding is None


def test_cancel_and_timeout_on_armed() -> None:
    ctrl = _make_controller()
    _, t = _feed(ctrl, "fist", 0.0, 0.2, 7)
    assert ctrl.mode == SystemMode.ARMED

    # Release fist and cancel with open_palm
    _, t = _feed(ctrl, UNKNOWN_GESTURE, t + 0.5, 0.1, 4)
    canceled = False
    for _ in range(8):
        d = ctrl.update("open_palm", t)
        t += 0.15
        if d.mode == SystemMode.ACTIVE:
            canceled = True
            break
    assert canceled
    assert ctrl.pending is None

    # Arm again and let timeout expire safely
    _, t = _feed(ctrl, UNKNOWN_GESTURE, t + 1.0, 0.1, 4)
    _, t = _feed(ctrl, "fist", t, 0.2, 7)
    assert ctrl.mode == SystemMode.ARMED
    d = ctrl.update(UNKNOWN_GESTURE, t + 10.0)
    assert d.mode == SystemMode.ACTIVE
    assert ctrl.pending is None


def test_pause_toggle_and_camera_disconnect_reset() -> None:
    ctrl = _make_controller()
    _, t = _feed(ctrl, "fist", 0.0, 0.2, 7)
    assert ctrl.mode == SystemMode.ARMED

    # Camera disconnect clears pending destructive confirmation safely
    err = ctrl.handle_camera_error()
    assert err.mode == SystemMode.ERROR
    assert ctrl.pending is None
    assert ctrl.mode == SystemMode.ACTIVE

    # Pause disables triggers
    p = ctrl.toggle_pause(t)
    assert p.mode == SystemMode.PAUSED
    for _ in range(10):
        d = ctrl.update("peace", t)
        t += 0.2
        assert d.execute_binding is None
