"""Hand landmark tracking wrapper (MediaPipe Tasks API + legacy Solutions fallback)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .models import HandData, Landmark, TrackingConfig

logger = logging.getLogger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """Raised when the MediaPipe HandLandmarker model asset file is missing."""


class LandmarkSmoother:
    """Exponential Moving Average (EMA) smoother per hand slot to suppress landmark jitter."""

    def __init__(self, alpha: float) -> None:
        self.alpha = max(0.05, min(float(alpha), 1.0))
        self._prev: Optional[tuple[Landmark, ...]] = None
        self._last_handedness: Optional[str] = None

    def reset(self) -> None:
        self._prev = None
        self._last_handedness = None

    def smooth(self, landmarks: tuple[Landmark, ...], handedness: str) -> tuple[Landmark, ...]:
        if (
            self._prev is None
            or len(self._prev) != len(landmarks)
            or (self._last_handedness and self._last_handedness != handedness)
        ):
            self._prev = landmarks
            self._last_handedness = handedness
            return landmarks

        a = self.alpha
        inv = 1.0 - a
        smoothed = tuple(
            Landmark(
                x=a * cur.x + inv * prev.x,
                y=a * cur.y + inv * prev.y,
                z=a * cur.z + inv * prev.z,
            )
            for cur, prev in zip(landmarks, self._prev)
        )
        self._prev = smoothed
        self._last_handedness = handedness
        return smoothed


def _compute_bbox(landmarks: tuple[Landmark, ...]) -> tuple[float, float, float, float]:
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    return (
        max(0.0, min(xs)),
        max(0.0, min(ys)),
        min(1.0, max(xs)),
        min(1.0, max(ys)),
    )


class HandTracker:
    """Detects 21 3D hand landmarks using MediaPipe Tasks (preferred) or Solutions fallback."""

    def __init__(self, config: TrackingConfig) -> None:
        self.config = config
        self._smoother = LandmarkSmoother(alpha=config.smoothing_alpha)
        self._backend_name = ""
        self._mp = None
        self._detector = None
        self._last_timestamp_ms = -1

        self._init_backend()

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def _init_backend(self) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe is not installed. Run: pip install -r requirements.txt"
            ) from exc

        self._mp = mp
        model_path = Path(self.config.model_path)

        # Preferred modern API (MediaPipe 0.10.x Tasks Vision)
        if hasattr(mp, "tasks"):
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            if not model_path.exists():
                # Only fall back to legacy Solutions if available; otherwise instruct user clearly.
                if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
                    logger.warning(
                        "Model file not found at %s; falling back to legacy mp.solutions.hands.",
                        model_path,
                    )
                    self._init_legacy(mp)
                    return
                raise ModelNotFoundError(
                    f"MediaPipe model not found at '{model_path}'.\n"
                    "Download it first by running: python download_model.py"
                )

            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=self.config.max_hands,
                min_hand_detection_confidence=self.config.min_detection_confidence,
                min_hand_presence_confidence=self.config.min_presence_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
            )
            self._detector = vision.HandLandmarker.create_from_options(options)
            self._backend_name = "tasks_hand_landmarker"
            logger.info("Initialized MediaPipe Tasks HandLandmarker (%s).", model_path.name)
            return

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._init_legacy(mp)
            return

        raise RuntimeError("Installed MediaPipe version does not expose Tasks or Solutions hand API.")

    def _init_legacy(self, mp) -> None:
        self._detector = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=self.config.max_hands,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        self._backend_name = "legacy_solutions_hands"
        logger.info("Initialized legacy MediaPipe Solutions Hands backend.")

    def reset_smoothing(self) -> None:
        self._smoother.reset()

    def detect(self, bgr_frame: np.ndarray) -> Optional[HandData]:
        """Run detection on one BGR frame and return the primary valid HandData, or None."""
        if self._detector is None or bgr_frame is None:
            return None

        h, w = bgr_frame.shape[:2]
        aspect = float(w) / float(max(h, 1))
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        raw_landmarks: Optional[tuple[Landmark, ...]] = None
        handedness = "Unknown"
        score = 0.0

        if self._backend_name == "tasks_hand_landmarker":
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(time.monotonic() * 1000)
            if timestamp_ms <= self._last_timestamp_ms:
                timestamp_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = timestamp_ms

            result = self._detector.detect_for_video(mp_image, timestamp_ms)
            if result.hand_landmarks:
                # Choose largest / highest-confidence hand if max_hands > 1
                idx = 0
                raw_landmarks = tuple(
                    Landmark(x=float(lm.x), y=float(lm.y), z=float(lm.z))
                    for lm in result.hand_landmarks[idx]
                )
                if result.handedness and result.handedness[idx]:
                    cls = result.handedness[idx][0]
                    handedness = str(cls.category_name or "Unknown")
                    score = float(cls.score or 0.0)
        else:
            result = self._detector.process(rgb_frame)
            if result.multi_hand_landmarks:
                idx = 0
                raw_landmarks = tuple(
                    Landmark(x=float(lm.x), y=float(lm.y), z=float(lm.z))
                    for lm in result.multi_hand_landmarks[idx].landmark
                )
                if result.multi_handedness and result.multi_handedness[idx].classification:
                    cls = result.multi_handedness[idx].classification[0]
                    handedness = str(cls.label or "Unknown")
                    score = float(cls.score or 0.0)

        if raw_landmarks is None or len(raw_landmarks) != 21:
            self._smoother.reset()
            return None

        bbox = _compute_bbox(raw_landmarks)
        bbox_height = max(0.0, bbox[3] - bbox[1])
        if bbox_height < self.config.min_hand_size:
            # Ignore distant background hands to prevent accidental triggers
            self._smoother.reset()
            return None

        smoothed = self._smoother.smooth(raw_landmarks, handedness)
        return HandData(
            landmarks=smoothed,
            handedness=handedness,
            score=score,
            bbox_norm=_compute_bbox(smoothed),
            image_aspect_ratio=aspect,
        )

    def close(self) -> None:
        if self._detector is not None:
            try:
                self._detector.close()
            except Exception:
                pass
            self._detector = None
