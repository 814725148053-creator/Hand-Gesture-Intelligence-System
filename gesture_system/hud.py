"""Lightweight OpenCV HUD overlay for status, landmarks, hold progress, and confirmation."""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from .models import (
    FINGER_NAMES,
    GestureResult,
    HandData,
    HudConfig,
    SafetyConfig,
    SafetyDecision,
    SystemMode,
)

# MediaPipe 21-landmark skeleton edges
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (0, 17),                                  # Palm base
)

# BGR colors
COL_BG = (24, 24, 28)
COL_TEXT = (242, 242, 245)
COL_MUTED = (170, 175, 185)
COL_ACTIVE = (76, 201, 120)
COL_PAUSED = (140, 150, 165)
COL_ARMED = (45, 165, 250)     # Bright amber-orange
COL_CRITICAL = (60, 75, 235)   # Crimson red
COL_DRYRUN = (230, 180, 50)    # Cyan-blue accent
COL_LINE = (90, 215, 170)
COL_JOINT = (245, 245, 255)


def _draw_panel(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int, color, alpha: float = 0.78) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


class HudRenderer:
    """Renders real-time telemetry and safety banners onto the camera preview."""

    def __init__(self, hud_config: HudConfig, safety_config: SafetyConfig) -> None:
        self.config = hud_config
        self.safety_config = safety_config
        self._last_toast = ""
        self._toast_until = 0.0
        self._toast_color = COL_ACTIVE

    def show_toast(self, message: str, success: bool = True, duration: float = 2.6) -> None:
        self._last_toast = message
        self._toast_until = time.monotonic() + duration
        self._toast_color = COL_ACTIVE if success else COL_CRITICAL

    def render_disconnected(self, width: int, height: int, error_message: str) -> np.ndarray:
        canvas = np.full((height, width, 3), COL_BG, dtype=np.uint8)
        cv2.putText(
            canvas,
            "CAMERA UNAVAILABLE",
            (40, height // 2 - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            COL_CRITICAL,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            error_message or "Attempting safe reconnect...",
            (40, height // 2 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            COL_TEXT,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Pending actions canceled safely. Press Q to quit.",
            (40, height // 2 + 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            COL_MUTED,
            1,
            cv2.LINE_AA,
        )
        return canvas

    def _draw_landmarks(self, frame: np.ndarray, hand: HandData) -> None:
        h, w = frame.shape[:2]
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], COL_LINE, 2, cv2.LINE_AA)
        for idx, pt in enumerate(pts):
            radius = 5 if idx in (4, 8, 12, 16, 20) else 3
            cv2.circle(frame, pt, radius, COL_JOINT, -1, cv2.LINE_AA)

    def render(
        self,
        frame: np.ndarray,
        hand: Optional[HandData],
        gesture: GestureResult,
        decision: SafetyDecision,
        fps: float,
        dry_run: bool,
    ) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]

        if hand is not None and self.config.show_landmarks:
            self._draw_landmarks(out, hand)

        # Top status bar
        _draw_panel(out, 0, 0, w, 52, COL_BG, alpha=0.82)
        mode_color = {
            SystemMode.ACTIVE: COL_ACTIVE,
            SystemMode.PAUSED: COL_PAUSED,
            SystemMode.ARMED: COL_ARMED,
            SystemMode.ERROR: COL_CRITICAL,
        }.get(decision.mode, COL_MUTED)

        cv2.circle(out, (22, 26), 7, mode_color, -1, cv2.LINE_AA)
        cv2.putText(
            out,
            decision.mode.value,
            (38, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            mode_color,
            2,
            cv2.LINE_AA,
        )

        # Dry-run safety pill
        if dry_run:
            cv2.rectangle(out, (145, 13), (255, 39), COL_DRYRUN, -1)
            cv2.putText(
                out,
                "DRY RUN",
                (160, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 15, 15),
                2,
                cv2.LINE_AA,
            )

        # Detected gesture & FPS on right
        info_x = 275 if dry_run else 155
        cv2.putText(
            out,
            f"Raw: {gesture.name}  |  Stable: {decision.stable_gesture}",
            (info_x, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            COL_TEXT,
            1,
            cv2.LINE_AA,
        )
        if self.config.show_fps:
            cv2.putText(
                out,
                f"{fps:4.1f} FPS",
                (w - 92, 31),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                COL_MUTED,
                1,
                cv2.LINE_AA,
            )

        # Finger state indicators (top-left below bar)
        if self.config.show_finger_states and gesture.features is not None:
            _draw_panel(out, 12, 64, 240, 100, COL_BG, alpha=0.68)
            labels = []
            for name in FINGER_NAMES:
                state = gesture.features.finger_states.get(name, "?")
                short = name[0].upper()
                sym = "E" if state == "extended" else ("C" if state == "curled" else "~")
                labels.append(f"{short}:{sym}")
            cv2.putText(
                out,
                "  ".join(labels),
                (22, 87),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                COL_TEXT,
                1,
                cv2.LINE_AA,
            )

        # High-visibility confirmation banner when ARMED
        if decision.mode == SystemMode.ARMED and decision.pending is not None:
            pending = decision.pending
            banner_color = COL_CRITICAL if pending.risk_level.value == "critical" else COL_ARMED
            remaining = max(0.0, pending.expires_at - time.monotonic())
            by1, by2 = h - 148, h - 66
            _draw_panel(out, 24, by1, w - 24, by2, banner_color, alpha=0.88)
            cv2.putText(
                out,
                f"CONFIRM REQUIRED: {pending.action_label}   ({remaining:.1f}s)",
                (42, by1 + 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.76,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                out,
                (
                    f"Show {self.safety_config.confirm_gesture.upper()} or press Y to EXECUTE   |   "
                    f"Show {self.safety_config.cancel_gesture.upper()} or press N/ESC to CANCEL"
                ),
                (42, by1 + 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (250, 250, 250),
                1,
                cv2.LINE_AA,
            )

        # Action toast notification
        if self._last_toast and time.monotonic() < self._toast_until and decision.mode != SystemMode.ARMED:
            _draw_panel(out, 24, h - 108, w - 24, h - 72, COL_BG, alpha=0.86)
            cv2.rectangle(out, (24, h - 108), (30, h - 72), self._toast_color, -1)
            cv2.putText(
                out,
                self._last_toast[:90],
                (42, h - 84),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.54,
                COL_TEXT,
                1,
                cv2.LINE_AA,
            )

        # Bottom control bar + hold progress bar
        _draw_panel(out, 0, h - 56, w, h, COL_BG, alpha=0.86)
        if decision.hold_progress > 0.01:
            bar_w = int((w - 28) * min(1.0, decision.hold_progress))
            cv2.rectangle(out, (14, h - 54), (w - 14, h - 46), (55, 58, 66), -1)
            cv2.rectangle(out, (14, h - 54), (14 + bar_w, h - 46), mode_color, -1)

        cv2.putText(
            out,
            decision.status_text[:95],
            (16, h - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            COL_TEXT,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            "P: Pause  Y/N: Confirm/Cancel  Q: Quit",
            (w - 310, h - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            COL_MUTED,
            1,
            cv2.LINE_AA,
        )
        return out
