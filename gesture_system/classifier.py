"""Scale- and rotation-invariant hand gesture classifier driven by declarative YAML rules."""

from __future__ import annotations

import math
from typing import Iterable

from .models import (
    FINGER_NAMES,
    UNKNOWN_GESTURE,
    ClassifierConfig,
    GestureResult,
    GestureRule,
    HandData,
    HandFeatures,
    Landmark,
)

# MediaPipe 21-landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

_FINGER_JOINTS = {
    "index": (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_TIP),
}

_DISTANCE_PAIRS = {
    "thumb_index": (THUMB_TIP, INDEX_TIP),
    "thumb_middle": (THUMB_TIP, MIDDLE_TIP),
    "thumb_ring": (THUMB_TIP, RING_TIP),
    "thumb_pinky": (THUMB_TIP, PINKY_TIP),
    "index_middle": (INDEX_TIP, MIDDLE_TIP),
    "middle_ring": (MIDDLE_TIP, RING_TIP),
    "ring_pinky": (RING_TIP, PINKY_TIP),
    "index_pinky": (INDEX_TIP, PINKY_TIP),
    "thumb_pinky_mcp": (THUMB_TIP, PINKY_MCP),
    "thumb_index_mcp": (THUMB_TIP, INDEX_MCP),
}


def _to_isotropic(lm: Landmark, aspect: float) -> tuple[float, float]:
    """Scale x by width/height so distances and angles are undistorted on widescreen frames."""
    return (lm.x * aspect, lm.y)


def _dist2d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle_deg(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    """Return interior angle ABC in degrees (0..180)."""
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    mag_ba = math.hypot(ba[0], ba[1])
    mag_bc = math.hypot(bc[0], bc[1])
    if mag_ba < 1e-6 or mag_bc < 1e-6:
        return 0.0
    cos_theta = (ba[0] * bc[0] + ba[1] * bc[1]) / (mag_ba * mag_bc)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))


def _cardinal_direction(
    start: tuple[float, float],
    end: tuple[float, float],
    cone_deg: float,
) -> str:
    """Classify 2D image-space vector into up/down/left/right with diagonal deadzones."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    if math.hypot(dx, dy) < 1e-6:
        return "neutral"

    # In image coords, y increases downward: (0, -1) is "up"
    angle = math.degrees(math.atan2(dy, dx))
    targets = (
        ("right", 0.0),
        ("down", 90.0),
        ("left", 180.0),
        ("up", -90.0),
    )
    for label, target in targets:
        diff = abs((angle - target + 180.0) % 360.0 - 180.0)
        if diff <= cone_deg:
            return label
    return "neutral"


class GestureClassifier:
    """Extracts geometric features from 21 hand landmarks and matches declarative rules."""

    def __init__(self, config: ClassifierConfig, rules: Iterable[GestureRule]) -> None:
        self.config = config
        # Evaluate higher-priority (more specific) rules first to prevent shadowing
        self.rules: list[GestureRule] = sorted(rules, key=lambda r: (-r.priority, r.name))

    def extract_features(self, hand: HandData) -> HandFeatures | None:
        """Compute scale- and aspect-normalized geometric features from a HandData sample."""
        if len(hand.landmarks) != 21:
            return None

        pts = [_to_isotropic(lm, hand.image_aspect_ratio) for lm in hand.landmarks]
        palm_size = _dist2d(pts[WRIST], pts[MIDDLE_MCP])
        if palm_size < 1e-4:
            return None

        cfg = self.config
        finger_states: dict[str, str] = {}

        # Non-thumb fingers: combine wrist-distance ratio AND PIP flexion angle
        # so detection works regardless of in-plane hand rotation.
        for name, (mcp, pip, tip) in _FINGER_JOINTS.items():
            dist_tip = _dist2d(pts[tip], pts[WRIST])
            dist_pip = max(_dist2d(pts[pip], pts[WRIST]), 1e-6)
            ratio = dist_tip / dist_pip
            angle = _angle_deg(pts[mcp], pts[pip], pts[tip])

            if ratio >= cfg.extended_distance_ratio and angle >= cfg.extended_angle_deg:
                finger_states[name] = "extended"
            elif ratio <= cfg.curled_distance_ratio or angle <= cfg.curled_angle_deg:
                finger_states[name] = "curled"
            else:
                finger_states[name] = "partial"

        # Thumb moves laterally, so combine IP angle with abduction ratios
        # relative to both pinky MCP and index MCP (handedness-invariant).
        thumb_ip_angle = _angle_deg(pts[THUMB_MCP], pts[THUMB_IP], pts[THUMB_TIP])
        pinky_ratio = _dist2d(pts[THUMB_TIP], pts[PINKY_MCP]) / palm_size
        index_ratio = _dist2d(pts[THUMB_TIP], pts[INDEX_MCP]) / palm_size

        if thumb_ip_angle >= cfg.thumb_extended_angle_deg and (
            pinky_ratio >= cfg.thumb_extended_pinky_ratio
            or index_ratio >= cfg.thumb_extended_index_ratio
        ):
            finger_states["thumb"] = "extended"
        elif pinky_ratio <= cfg.thumb_curled_pinky_ratio or (
            thumb_ip_angle <= cfg.thumb_curled_angle_deg
            and index_ratio <= cfg.thumb_curled_index_ratio
        ):
            finger_states["thumb"] = "curled"
        else:
            finger_states["thumb"] = "partial"

        distances = {
            key: _dist2d(pts[i], pts[j]) / palm_size
            for key, (i, j) in _DISTANCE_PAIRS.items()
        }

        return HandFeatures(
            palm_size=palm_size,
            finger_states=finger_states,
            thumb_direction=_cardinal_direction(pts[THUMB_MCP], pts[THUMB_TIP], cfg.direction_cone_deg),
            index_direction=_cardinal_direction(pts[INDEX_MCP], pts[INDEX_TIP], cfg.direction_cone_deg),
            palm_direction=_cardinal_direction(pts[WRIST], pts[MIDDLE_MCP], cfg.direction_cone_deg),
            distances=distances,
        )

    def _rule_matches(self, rule: GestureRule, features: HandFeatures) -> bool:
        for finger in FINGER_NAMES:
            required = rule.fingers.get(finger, "any")
            if required != "any" and features.finger_states.get(finger) != required:
                return False

        if rule.thumb_direction != "any" and features.thumb_direction != rule.thumb_direction:
            return False
        if rule.index_direction != "any" and features.index_direction != rule.index_direction:
            return False
        if rule.palm_direction != "any" and features.palm_direction != rule.palm_direction:
            return False

        for pair, max_val in rule.max_distances.items():
            if pair not in features.distances or features.distances[pair] > max_val:
                return False
        for pair, min_val in rule.min_distances.items():
            if pair not in features.distances or features.distances[pair] < min_val:
                return False

        return True

    def classify(self, hand: HandData | None) -> GestureResult:
        """Classify a single tracked hand; returns UNKNOWN_GESTURE when ambiguous."""
        if hand is None:
            return GestureResult(name=UNKNOWN_GESTURE, confidence=0.0, features=None)

        features = self.extract_features(hand)
        if features is None:
            return GestureResult(name=UNKNOWN_GESTURE, confidence=0.0, features=None)

        for rule in self.rules:
            if self._rule_matches(rule, features):
                # Confidence reflects detector score penalized slightly if any finger is partial
                partial_count = sum(1 for s in features.finger_states.values() if s == "partial")
                confidence = max(0.0, min(1.0, hand.score * (1.0 - 0.1 * partial_count)))
                return GestureResult(name=rule.name, confidence=confidence, features=features)

        return GestureResult(name=UNKNOWN_GESTURE, confidence=0.0, features=features)
