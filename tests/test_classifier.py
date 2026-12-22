"""Unit tests for GestureClassifier using synthetic 21-landmark hand poses."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from gesture_system.actions import create_default_registry
from gesture_system.classifier import GestureClassifier
from gesture_system.config_loader import load_config
from gesture_system.models import UNKNOWN_GESTURE, HandData, Landmark

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def _make_hand(
    thumb_ext: bool,
    index_ext: bool,
    middle_ext: bool,
    ring_ext: bool,
    pinky_ext: bool,
    *,
    thumb_dir: str = "side",  # "side" | "up" | "down"
    index_down: bool = False,
    peace_spread: float = 0.0,
    pinch_thumb_index: bool = False,
    scale: float = 1.0,
    offset: tuple[float, float] = (0.5, 0.7),
    aspect: float = 1.0,
    handedness: str = "Right",
) -> HandData:
    """Construct a geometrically consistent 21-landmark hand for unit testing."""
    ox, oy = offset

    def pt(x: float, y: float, z: float = 0.0) -> Landmark:
        # Convert isotropic unit coordinates back into normalized image space
        return Landmark(x=ox + (x * scale) / aspect, y=oy + y * scale, z=z)

    # Base palm landmarks (palm_size = dist(wrist(0), middle_mcp(9)) = 0.20)
    pts: list[Landmark] = [pt(0.0, 0.0)] * 21
    pts[0] = pt(0.0, 0.0)      # WRIST
    pts[5] = pt(-0.07, -0.19)  # INDEX_MCP
    pts[9] = pt(0.00, -0.20)   # MIDDLE_MCP
    pts[13] = pt(0.06, -0.19)  # RING_MCP
    pts[17] = pt(0.11, -0.16)  # PINKY_MCP

    # Helper to place a non-thumb finger (MCP -> PIP -> DIP -> TIP)
    def set_finger(mcp_idx: int, x_base: float, y_base: float, ext: bool, dx_tip: float = 0.0, down: bool = False):
        if down:
            # Point finger straight down below wrist
            pts[mcp_idx + 1] = pt(x_base, y_base + 0.08)
            pts[mcp_idx + 2] = pt(x_base, y_base + 0.15)
            pts[mcp_idx + 3] = pt(x_base + dx_tip, y_base + 0.22)
        elif ext:
            pts[mcp_idx + 1] = pt(x_base + dx_tip * 0.4, y_base - 0.09)
            pts[mcp_idx + 2] = pt(x_base + dx_tip * 0.7, y_base - 0.16)
            pts[mcp_idx + 3] = pt(x_base + dx_tip, y_base - 0.22)
        else:
            # Curled finger: PIP above MCP, TIP bent back toward palm/wrist (angle < 90 deg)
            pts[mcp_idx + 1] = pt(x_base, y_base - 0.06)
            pts[mcp_idx + 2] = pt(x_base + 0.02, y_base + 0.02)
            pts[mcp_idx + 3] = pt(x_base + 0.01, y_base + 0.08)

    set_finger(5, -0.07, -0.19, index_ext, dx_tip=-peace_spread)
    set_finger(9, 0.00, -0.20, middle_ext, dx_tip=peace_spread)
    set_finger(13, 0.06, -0.19, ring_ext)
    set_finger(17, 0.11, -0.16, pinky_ext)

    # Thumb landmarks (1=CMC, 2=MCP, 3=IP, 4=TIP)
    if pinch_thumb_index:
        # Place thumb tip touching index tip for OK sign
        pts[1] = pt(-0.06, -0.04)
        pts[2] = pt(-0.11, -0.10)
        pts[3] = pt(-0.12, -0.18)
        pts[4] = pt(-0.08, -0.26)
        pts[5] = pt(-0.07, -0.19)
        pts[6] = pt(-0.11, -0.24)
        pts[7] = pt(-0.10, -0.27)
        pts[8] = pt(-0.08, -0.26)
    elif thumb_ext and thumb_dir == "up":
        pts[1] = pt(-0.06, -0.06)
        pts[2] = pt(-0.10, -0.12)
        pts[3] = pt(-0.11, -0.21)
        pts[4] = pt(-0.11, -0.31)
    elif thumb_ext and thumb_dir == "down":
        pts[1] = pt(-0.06, -0.04)
        pts[2] = pt(-0.10, 0.02)
        pts[3] = pt(-0.11, 0.12)
        pts[4] = pt(-0.11, 0.22)
    elif thumb_ext:
        pts[1] = pt(-0.07, -0.05)
        pts[2] = pt(-0.14, -0.09)
        pts[3] = pt(-0.21, -0.13)
        pts[4] = pt(-0.28, -0.17)
    else:
        # Tucked tightly across palm toward pinky MCP
        pts[1] = pt(-0.04, -0.04)
        pts[2] = pt(-0.02, -0.09)
        pts[3] = pt(0.03, -0.10)
        pts[4] = pt(0.05, -0.08)

    if index_down:
        # Rotate the pointing_up hand 180 degrees around the wrist so anatomy stays realistic
        pts = [Landmark(x=2 * ox - lm.x, y=2 * oy - lm.y, z=lm.z) for lm in pts]
    elif handedness == "Left":
        # Mirror horizontally around origin
        pts = [Landmark(x=2 * ox - lm.x, y=lm.y, z=lm.z) for lm in pts]

    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    return HandData(
        landmarks=tuple(pts),
        handedness=handedness,
        score=0.95,
        bbox_norm=(min(xs), min(ys), max(xs), max(ys)),
        image_aspect_ratio=aspect,
    )


@pytest.fixture
def classifier() -> GestureClassifier:
    cfg = load_config(CONFIG_PATH, create_default_registry())
    return GestureClassifier(cfg.classifier, cfg.gestures.values())


@pytest.mark.parametrize(
    "expected,kwargs",
    [
        ("open_palm", dict(thumb_ext=True, index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=True)),
        ("four_fingers", dict(thumb_ext=False, index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=True)),
        ("three_fingers", dict(thumb_ext=False, index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=False)),
        ("peace", dict(thumb_ext=False, index_ext=True, middle_ext=True, ring_ext=False, pinky_ext=False, peace_spread=0.05)),
        ("pointing_up", dict(thumb_ext=False, index_ext=True, middle_ext=False, ring_ext=False, pinky_ext=False)),
        ("pointing_down", dict(thumb_ext=False, index_ext=True, middle_ext=False, ring_ext=False, pinky_ext=False, index_down=True)),
        ("rock_on", dict(thumb_ext=False, index_ext=True, middle_ext=False, ring_ext=False, pinky_ext=True)),
        ("spiderman", dict(thumb_ext=True, index_ext=True, middle_ext=False, ring_ext=False, pinky_ext=True)),
        ("l_shape", dict(thumb_ext=True, index_ext=True, middle_ext=False, ring_ext=False, pinky_ext=False)),
        ("call_me", dict(thumb_ext=True, index_ext=False, middle_ext=False, ring_ext=False, pinky_ext=True)),
        ("pinky_up", dict(thumb_ext=False, index_ext=False, middle_ext=False, ring_ext=False, pinky_ext=True)),
        ("thumbs_up", dict(thumb_ext=True, index_ext=False, middle_ext=False, ring_ext=False, pinky_ext=False, thumb_dir="up")),
        ("thumbs_down", dict(thumb_ext=True, index_ext=False, middle_ext=False, ring_ext=False, pinky_ext=False, thumb_dir="down")),
        ("ok_sign", dict(thumb_ext=False, index_ext=False, middle_ext=True, ring_ext=True, pinky_ext=True, pinch_thumb_index=True)),
        ("fist", dict(thumb_ext=False, index_ext=False, middle_ext=False, ring_ext=False, pinky_ext=False)),
    ],
)
def test_all_default_gestures_recognized(classifier: GestureClassifier, expected: str, kwargs: dict) -> None:
    hand = _make_hand(**kwargs)
    result = classifier.classify(hand)
    assert result.name == expected
    assert result.confidence > 0.5


def test_scale_and_aspect_invariance(classifier: GestureClassifier) -> None:
    for scale in (0.4, 1.0, 1.8):
        for aspect in (1.0, 16 / 9):
            hand = _make_hand(
                thumb_ext=True,
                index_ext=True,
                middle_ext=False,
                ring_ext=False,
                pinky_ext=True,
                scale=scale,
                aspect=aspect,
            )
            assert classifier.classify(hand).name == "spiderman"


def test_left_and_right_handedness(classifier: GestureClassifier) -> None:
    for handedness in ("Right", "Left"):
        hand = _make_hand(
            thumb_ext=True,
            index_ext=False,
            middle_ext=False,
            ring_ext=False,
            pinky_ext=False,
            thumb_dir="up",
            handedness=handedness,
        )
        assert classifier.classify(hand).name == "thumbs_up"


def test_none_and_unrecognized_return_unknown(classifier: GestureClassifier) -> None:
    assert classifier.classify(None).name == UNKNOWN_GESTURE

    # Peace fingers pressed together (below min spread) should not trigger peace
    closed_two = _make_hand(
        thumb_ext=False,
        index_ext=True,
        middle_ext=True,
        ring_ext=False,
        pinky_ext=False,
        peace_spread=0.0,
    )
    assert classifier.classify(closed_two).name == UNKNOWN_GESTURE
