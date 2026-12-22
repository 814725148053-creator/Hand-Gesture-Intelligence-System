"""YAML configuration loading and strict schema validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .actions.registry import ActionRegistry
from .models import (
    FINGER_NAMES,
    VALID_DIRECTIONS,
    VALID_FINGER_STATES,
    AppConfig,
    BindingConfig,
    CameraConfig,
    ClassifierConfig,
    GestureRule,
    HudConfig,
    LightingConfig,
    SafetyConfig,
    TrackingConfig,
)


class ConfigError(ValueError):
    """Raised when the YAML configuration file is invalid or incomplete."""


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"Section '{name}' must be a mapping (dict).")
    return value


def _check_range(value: float | int, name: str, lo: float, hi: float) -> None:
    if not (lo <= value <= hi):
        raise ConfigError(f"Config '{name}' must be in [{lo}, {hi}], got {value}.")


def _parse_camera(raw: dict[str, Any]) -> CameraConfig:
    cam = _require_mapping(raw.get("camera", {}), "camera")
    light_raw = _require_mapping(cam.get("lighting", {}), "camera.lighting")
    lighting = LightingConfig(
        enabled=bool(light_raw.get("enabled", True)),
        clahe_clip_limit=float(light_raw.get("clahe_clip_limit", 2.0)),
        clahe_tile_size=int(light_raw.get("clahe_tile_size", 8)),
        dark_luma_threshold=float(light_raw.get("dark_luma_threshold", 75.0)),
        bright_luma_threshold=float(light_raw.get("bright_luma_threshold", 195.0)),
        target_luma=float(light_raw.get("target_luma", 130.0)),
    )
    _check_range(lighting.clahe_clip_limit, "camera.lighting.clahe_clip_limit", 0.5, 10.0)
    _check_range(lighting.clahe_tile_size, "camera.lighting.clahe_tile_size", 2, 32)
    _check_range(lighting.target_luma, "camera.lighting.target_luma", 40.0, 220.0)

    cfg = CameraConfig(
        index=int(cam.get("index", 0)),
        width=int(cam.get("width", 960)),
        height=int(cam.get("height", 540)),
        fps=int(cam.get("fps", 30)),
        mirror=bool(cam.get("mirror", True)),
        use_dshow_on_windows=bool(cam.get("use_dshow_on_windows", True)),
        reconnect_initial_delay=float(cam.get("reconnect_initial_delay", 0.5)),
        reconnect_max_delay=float(cam.get("reconnect_max_delay", 5.0)),
        max_consecutive_failures=int(cam.get("max_consecutive_failures", 15)),
        lighting=lighting,
    )
    _check_range(cfg.index, "camera.index", 0, 16)
    _check_range(cfg.width, "camera.width", 160, 3840)
    _check_range(cfg.height, "camera.height", 120, 2160)
    _check_range(cfg.fps, "camera.fps", 5, 120)
    _check_range(cfg.max_consecutive_failures, "camera.max_consecutive_failures", 1, 200)
    return cfg


def _parse_tracking(raw: dict[str, Any], base_dir: Path) -> TrackingConfig:
    tr = _require_mapping(raw.get("tracking", {}), "tracking")
    model_path = str(tr.get("model_path", "models/hand_landmarker.task"))
    resolved = Path(model_path)
    if not resolved.is_absolute():
        resolved = (base_dir / resolved).resolve()

    cfg = TrackingConfig(
        model_path=str(resolved),
        max_hands=int(tr.get("max_hands", 1)),
        min_detection_confidence=float(tr.get("min_detection_confidence", 0.65)),
        min_presence_confidence=float(tr.get("min_presence_confidence", 0.65)),
        min_tracking_confidence=float(tr.get("min_tracking_confidence", 0.60)),
        min_hand_size=float(tr.get("min_hand_size", 0.14)),
        smoothing_alpha=float(tr.get("smoothing_alpha", 0.45)),
    )
    _check_range(cfg.max_hands, "tracking.max_hands", 1, 2)
    _check_range(cfg.min_detection_confidence, "tracking.min_detection_confidence", 0.1, 0.99)
    _check_range(cfg.min_presence_confidence, "tracking.min_presence_confidence", 0.1, 0.99)
    _check_range(cfg.min_tracking_confidence, "tracking.min_tracking_confidence", 0.1, 0.99)
    _check_range(cfg.min_hand_size, "tracking.min_hand_size", 0.02, 0.9)
    _check_range(cfg.smoothing_alpha, "tracking.smoothing_alpha", 0.05, 1.0)
    return cfg


def _parse_classifier(raw: dict[str, Any]) -> ClassifierConfig:
    cl = _require_mapping(raw.get("classifier", {}), "classifier")
    cfg = ClassifierConfig(
        extended_distance_ratio=float(cl.get("extended_distance_ratio", 1.15)),
        curled_distance_ratio=float(cl.get("curled_distance_ratio", 0.96)),
        extended_angle_deg=float(cl.get("extended_angle_deg", 148.0)),
        curled_angle_deg=float(cl.get("curled_angle_deg", 118.0)),
        thumb_extended_angle_deg=float(cl.get("thumb_extended_angle_deg", 145.0)),
        thumb_curled_angle_deg=float(cl.get("thumb_curled_angle_deg", 132.0)),
        thumb_extended_pinky_ratio=float(cl.get("thumb_extended_pinky_ratio", 1.15)),
        thumb_curled_pinky_ratio=float(cl.get("thumb_curled_pinky_ratio", 0.92)),
        thumb_extended_index_ratio=float(cl.get("thumb_extended_index_ratio", 0.68)),
        thumb_curled_index_ratio=float(cl.get("thumb_curled_index_ratio", 0.52)),
        direction_cone_deg=float(cl.get("direction_cone_deg", 42.0)),
    )
    if cfg.curled_distance_ratio >= cfg.extended_distance_ratio:
        raise ConfigError("classifier.curled_distance_ratio must be < extended_distance_ratio.")
    if cfg.curled_angle_deg >= cfg.extended_angle_deg:
        raise ConfigError("classifier.curled_angle_deg must be < extended_angle_deg.")
    _check_range(cfg.direction_cone_deg, "classifier.direction_cone_deg", 10.0, 60.0)
    return cfg


def _parse_gestures(raw: dict[str, Any]) -> dict[str, GestureRule]:
    g_raw = _require_mapping(raw.get("gestures", {}), "gestures")
    if not g_raw:
        raise ConfigError("At least one gesture must be defined under 'gestures'.")

    rules: dict[str, GestureRule] = {}
    for name, spec in g_raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("Gesture names must be non-empty strings.")
        data = _require_mapping(spec, f"gestures.{name}")
        fingers_raw = _require_mapping(data.get("fingers", {}), f"gestures.{name}.fingers")

        fingers: dict[str, str] = {}
        for finger in FINGER_NAMES:
            state = str(fingers_raw.get(finger, "any")).lower()
            if state not in VALID_FINGER_STATES:
                raise ConfigError(
                    f"gestures.{name}.fingers.{finger} must be one of {VALID_FINGER_STATES}, got '{state}'."
                )
            fingers[finger] = state

        for extra_key in fingers_raw:
            if extra_key not in FINGER_NAMES:
                raise ConfigError(f"Unknown finger '{extra_key}' in gestures.{name}.fingers.")

        def _dir(key: str) -> str:
            val = str(data.get(key, "any")).lower()
            if val not in VALID_DIRECTIONS:
                raise ConfigError(
                    f"gestures.{name}.{key} must be one of {VALID_DIRECTIONS}, got '{val}'."
                )
            return val

        max_d = {str(k): float(v) for k, v in _require_mapping(data.get("max_distances", {}), f"gestures.{name}.max_distances").items()}
        min_d = {str(k): float(v) for k, v in _require_mapping(data.get("min_distances", {}), f"gestures.{name}.min_distances").items()}

        rules[name] = GestureRule(
            name=name,
            description=str(data.get("description", "")),
            fingers=fingers,
            priority=int(data.get("priority", 50)),
            thumb_direction=_dir("thumb_direction"),
            index_direction=_dir("index_direction"),
            palm_direction=_dir("palm_direction"),
            max_distances=max_d,
            min_distances=min_d,
        )
    return rules


def _parse_safety(raw: dict[str, Any], gestures: dict[str, GestureRule]) -> SafetyConfig:
    sf = _require_mapping(raw.get("safety", {}), "safety")
    cfg = SafetyConfig(
        enabled_on_start=bool(sf.get("enabled_on_start", True)),
        dry_run=bool(sf.get("dry_run", True)),
        stability_frames=int(sf.get("stability_frames", 8)),
        stability_window=int(sf.get("stability_window", 12)),
        stability_ratio=float(sf.get("stability_ratio", 0.75)),
        release_frames=int(sf.get("release_frames", 5)),
        global_cooldown_seconds=float(sf.get("global_cooldown_seconds", 0.75)),
        confirm_gesture=str(sf.get("confirm_gesture", "thumbs_up")),
        cancel_gesture=str(sf.get("cancel_gesture", "open_palm")),
        confirm_delay_seconds=float(sf.get("confirm_delay_seconds", 0.6)),
        confirm_hold_seconds=float(sf.get("confirm_hold_seconds", 0.75)),
        cancel_hold_seconds=float(sf.get("cancel_hold_seconds", 0.35)),
        confirm_timeout_seconds=float(sf.get("confirm_timeout_seconds", 8.0)),
        pause_gesture=str(sf.get("pause_gesture", "ok_sign")),
        pause_hold_seconds=float(sf.get("pause_hold_seconds", 1.3)),
        shutdown_grace_seconds=int(sf.get("shutdown_grace_seconds", 10)),
    )
    _check_range(cfg.stability_frames, "safety.stability_frames", 1, 60)
    _check_range(cfg.stability_window, "safety.stability_window", 1, 90)
    _check_range(cfg.stability_ratio, "safety.stability_ratio", 0.5, 1.0)
    if cfg.stability_frames > cfg.stability_window:
        raise ConfigError("safety.stability_frames must be <= safety.stability_window.")
    _check_range(cfg.release_frames, "safety.release_frames", 1, 40)
    _check_range(cfg.confirm_timeout_seconds, "safety.confirm_timeout_seconds", 2.0, 30.0)
    _check_range(cfg.shutdown_grace_seconds, "safety.shutdown_grace_seconds", 5, 120)

    for field_name in ("confirm_gesture", "cancel_gesture", "pause_gesture"):
        g_name = getattr(cfg, field_name)
        if g_name and g_name not in gestures:
            raise ConfigError(f"safety.{field_name} references undefined gesture '{g_name}'.")
    if cfg.confirm_gesture == cfg.cancel_gesture:
        raise ConfigError("safety.confirm_gesture and safety.cancel_gesture must be different.")
    return cfg


def _parse_bindings(
    raw: dict[str, Any],
    gestures: dict[str, GestureRule],
    registry: ActionRegistry,
) -> dict[str, BindingConfig]:
    b_raw = _require_mapping(raw.get("bindings", {}), "bindings")
    bindings: dict[str, BindingConfig] = {}
    for gesture_name, spec in b_raw.items():
        if gesture_name not in gestures:
            raise ConfigError(f"bindings.{gesture_name} references undefined gesture '{gesture_name}'.")
        data = _require_mapping(spec, f"bindings.{gesture_name}")
        action_id = str(data.get("action", "")).strip()
        if not registry.has(action_id):
            raise ConfigError(f"bindings.{gesture_name} references unknown action '{action_id}'.")

        params_raw = data.get("params", {}) or {}
        if not isinstance(params_raw, dict):
            raise ConfigError(f"bindings.{gesture_name}.params must be a mapping.")

        # Validate required command for launch_app
        if action_id == "launch_app" and not str(params_raw.get("command", "")).strip():
            raise ConfigError(f"bindings.{gesture_name} (launch_app) requires non-empty params.command.")

        req_confirm_raw = data.get("requires_confirmation", None)
        req_confirm = None if req_confirm_raw is None else bool(req_confirm_raw)

        binding = BindingConfig(
            gesture=gesture_name,
            action=action_id,
            params=dict(params_raw),
            enabled=bool(data.get("enabled", True)),
            hold_seconds=float(data.get("hold_seconds", 0.8)),
            cooldown_seconds=float(data.get("cooldown_seconds", 1.0)),
            repeatable=bool(data.get("repeatable", False)),
            repeat_interval_seconds=float(data.get("repeat_interval_seconds", 0.35)),
            requires_confirmation=req_confirm,
        )
        _check_range(binding.hold_seconds, f"bindings.{gesture_name}.hold_seconds", 0.1, 10.0)
        _check_range(binding.cooldown_seconds, f"bindings.{gesture_name}.cooldown_seconds", 0.0, 60.0)
        _check_range(
            binding.repeat_interval_seconds,
            f"bindings.{gesture_name}.repeat_interval_seconds",
            0.05,
            10.0,
        )
        bindings[gesture_name] = binding
    return bindings


def _parse_hud(raw: dict[str, Any]) -> HudConfig:
    h = _require_mapping(raw.get("hud", {}), "hud")
    return HudConfig(
        show_window=bool(h.get("show_window", True)),
        window_title=str(h.get("window_title", "Gesture Control")),
        show_landmarks=bool(h.get("show_landmarks", True)),
        show_fps=bool(h.get("show_fps", True)),
        show_finger_states=bool(h.get("show_finger_states", True)),
    )


def load_config(config_path: str | Path, registry: ActionRegistry) -> AppConfig:
    """Load, parse, and strictly validate `config.yaml`."""
    path = Path(config_path).resolve()
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML syntax in {path}: {exc}") from exc

    if raw is None:
        raise ConfigError(f"Configuration file is empty: {path}")
    root = _require_mapping(raw, "root")

    gestures = _parse_gestures(root)
    return AppConfig(
        camera=_parse_camera(root),
        tracking=_parse_tracking(root, path.parent),
        classifier=_parse_classifier(root),
        safety=_parse_safety(root, gestures),
        hud=_parse_hud(root),
        gestures=gestures,
        bindings=_parse_bindings(root, gestures, registry),
    )
