"""Core data models shared across the gesture pipeline, safety engine, and actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
VALID_FINGER_STATES = ("extended", "curled", "any")
VALID_DIRECTIONS = ("up", "down", "left", "right", "any")
UNKNOWN_GESTURE = "UNKNOWN"


class SystemMode(str, Enum):
    """High-level operational state of the safety controller."""

    ACTIVE = "ACTIVE"
    PAUSED = "PAUSED"
    ARMED = "ARMED"
    ERROR = "ERROR"


class RiskLevel(str, Enum):
    """Risk classification for desktop actions."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass(frozen=True)
class Landmark:
    """Single 3D hand landmark in normalized image coordinates."""

    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True)
class HandData:
    """Tracked hand output from the landmark detector."""

    landmarks: tuple[Landmark, ...]  # Length 21 (MediaPipe indexing)
    handedness: str  # "Left" | "Right" | "Unknown"
    score: float
    bbox_norm: tuple[float, float, float, float]  # (x_min, y_min, x_max, y_max)
    image_aspect_ratio: float = 1.0  # width / height for isotropic math

    @property
    def bbox_height(self) -> float:
        return max(0.0, self.bbox_norm[3] - self.bbox_norm[1])

    @property
    def bbox_width(self) -> float:
        return max(0.0, self.bbox_norm[2] - self.bbox_norm[0])


@dataclass(frozen=True)
class HandFeatures:
    """Scale- and rotation-normalized geometric features for classification."""

    palm_size: float
    finger_states: dict[str, str]  # finger -> "extended" | "curled" | "partial"
    thumb_direction: str  # "up" | "down" | "left" | "right" | "neutral"
    index_direction: str
    palm_direction: str
    distances: dict[str, float]  # normalized pairwise distances (divided by palm_size)


@dataclass(frozen=True)
class GestureResult:
    """Output of a single-frame gesture classification."""

    name: str  # Gesture ID or UNKNOWN_GESTURE
    confidence: float  # 0.0 .. 1.0
    features: Optional[HandFeatures] = None


@dataclass(frozen=True)
class GestureRule:
    """Declarative rule defining a single hand gesture."""

    name: str
    description: str
    fingers: dict[str, str]
    priority: int = 50
    thumb_direction: str = "any"
    index_direction: str = "any"
    palm_direction: str = "any"
    max_distances: dict[str, float] = field(default_factory=dict)
    min_distances: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class BindingConfig:
    """Maps a gesture ID to a desktop action with safety/timing rules."""

    gesture: str
    action: str
    params: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    hold_seconds: float = 0.8
    cooldown_seconds: float = 1.0
    repeatable: bool = False
    repeat_interval_seconds: float = 0.35
    requires_confirmation: Optional[bool] = None  # None -> use action's default


@dataclass(frozen=True)
class LightingConfig:
    enabled: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_size: int = 8
    dark_luma_threshold: float = 75.0
    bright_luma_threshold: float = 195.0
    target_luma: float = 130.0


@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    width: int = 960
    height: int = 540
    fps: int = 30
    mirror: bool = True
    use_dshow_on_windows: bool = True
    reconnect_initial_delay: float = 0.5
    reconnect_max_delay: float = 5.0
    max_consecutive_failures: int = 15
    lighting: LightingConfig = field(default_factory=LightingConfig)


@dataclass(frozen=True)
class TrackingConfig:
    model_path: str = "models/hand_landmarker.task"
    max_hands: int = 1
    min_detection_confidence: float = 0.65
    min_presence_confidence: float = 0.65
    min_tracking_confidence: float = 0.60
    min_hand_size: float = 0.14
    smoothing_alpha: float = 0.45


@dataclass(frozen=True)
class ClassifierConfig:
    extended_distance_ratio: float = 1.15
    curled_distance_ratio: float = 0.96
    extended_angle_deg: float = 148.0
    curled_angle_deg: float = 118.0
    thumb_extended_angle_deg: float = 145.0
    thumb_curled_angle_deg: float = 132.0
    thumb_extended_pinky_ratio: float = 1.15
    thumb_curled_pinky_ratio: float = 0.92
    thumb_extended_index_ratio: float = 0.68
    thumb_curled_index_ratio: float = 0.52
    direction_cone_deg: float = 42.0


@dataclass(frozen=True)
class SafetyConfig:
    enabled_on_start: bool = True
    dry_run: bool = True
    stability_frames: int = 8
    stability_window: int = 12
    stability_ratio: float = 0.75
    release_frames: int = 5
    global_cooldown_seconds: float = 0.75
    confirm_gesture: str = "thumbs_up"
    cancel_gesture: str = "open_palm"
    confirm_delay_seconds: float = 0.6
    confirm_hold_seconds: float = 0.75
    cancel_hold_seconds: float = 0.35
    confirm_timeout_seconds: float = 8.0
    pause_gesture: str = "ok_sign"
    pause_hold_seconds: float = 1.3
    shutdown_grace_seconds: int = 10


@dataclass(frozen=True)
class HudConfig:
    show_window: bool = True
    window_title: str = "Gesture Control"
    show_landmarks: bool = True
    show_fps: bool = True
    show_finger_states: bool = True


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig
    tracking: TrackingConfig
    classifier: ClassifierConfig
    safety: SafetyConfig
    hud: HudConfig
    gestures: dict[str, GestureRule]
    bindings: dict[str, BindingConfig]


@dataclass(frozen=True)
class ActionResult:
    """Outcome reported by an OS action execution."""

    success: bool
    message: str
    dry_run: bool = False


@dataclass(frozen=True)
class PendingConfirmation:
    """Represents a destructive action waiting for explicit user approval."""

    gesture: str
    binding: BindingConfig
    action_label: str
    risk_level: RiskLevel
    armed_at: float
    expires_at: float
    requires_release_first: bool = True
    released_source_gesture: bool = False


@dataclass(frozen=True)
class SafetyDecision:
    """Result returned by SafetyController.update() each frame."""

    mode: SystemMode
    stable_gesture: str
    hold_progress: float  # 0.0 .. 1.0 for active hold bar
    status_text: str
    execute_binding: Optional[BindingConfig] = None
    pending: Optional[PendingConfirmation] = None
    mode_changed: bool = False
    event_message: str = ""
