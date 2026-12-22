"""Resilient webcam capture with exponential-backoff reconnection and lighting normalization."""

from __future__ import annotations

import logging
import sys
import time
from typing import Optional

import cv2
import numpy as np

from .models import CameraConfig, LightingConfig

logger = logging.getLogger(__name__)


class LightingNormalizer:
    """Stabilizes uneven or dim room lighting on the LAB luminance channel only.

    Operating strictly on L preserves chromatic ratios so MediaPipe's palm detector
    remains accurate across warm lamps, cool daylight, and mild backlighting.
    """

    def __init__(self, config: LightingConfig) -> None:
        self.config = config
        self._clahe = cv2.createCLAHE(
            clipLimit=config.clahe_clip_limit,
            tileGridSize=(config.clahe_tile_size, config.clahe_tile_size),
        )
        self._lut_cache: dict[int, np.ndarray] = {}

    def _apply_gamma(self, channel: np.ndarray, gamma: float) -> np.ndarray:
        key = int(round(gamma * 20))  # Quantize to 0.05 increments for fast LUT caching
        lut = self._lut_cache.get(key)
        if lut is None:
            q_gamma = max(0.35, min(key / 20.0, 2.5))
            inv_gamma = 1.0 / q_gamma
            lut = np.array(
                [((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)],
                dtype=np.uint8,
            )
            self._lut_cache[key] = lut
        return cv2.LUT(channel, lut)

    def normalize(self, bgr_frame: np.ndarray) -> np.ndarray:
        if not self.config.enabled:
            return bgr_frame

        lab = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)

        mean_l = float(np.mean(l_ch))
        if mean_l > 1.0 and (
            mean_l < self.config.dark_luma_threshold
            or mean_l > self.config.bright_luma_threshold
        ):
            # Solve gamma so mean_l maps closer to target_luma: (m/255)^(1/g) = t/255
            ratio_in = max(0.04, min(mean_l / 255.0, 0.96))
            ratio_out = max(0.15, min(self.config.target_luma / 255.0, 0.85))
            gamma = np.log(ratio_in) / np.log(ratio_out)
            gamma = float(np.clip(gamma, 0.45, 2.2))
            l_ch = self._apply_gamma(l_ch, gamma)

        l_ch = self._clahe.apply(l_ch)
        merged = cv2.merge((l_ch, a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


class ResilientCamera:
    """Wraps OpenCV VideoCapture with automatic reconnect and safe error states."""

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._normalizer = LightingNormalizer(config.lighting)
        self._cap: Optional[cv2.VideoCapture] = None
        self._consecutive_failures = 0
        self._reconnect_delay = config.reconnect_initial_delay
        self._next_reconnect_time = 0.0
        self._connected = False
        self.last_error = ""

    @property
    def is_connected(self) -> bool:
        return self._connected

    def open(self) -> bool:
        """Attempt to open the configured webcam device."""
        self.release()
        backends = [cv2.CAP_ANY]
        if sys.platform == "win32" and self.config.use_dshow_on_windows:
            backends = [cv2.CAP_DSHOW, cv2.CAP_ANY]

        for backend in backends:
            cap = cv2.VideoCapture(self.config.index, backend)
            if not cap.isOpened():
                cap.release()
                continue

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            cap.set(cv2.CAP_PROP_FPS, self.config.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            ok, _ = cap.read()
            if ok:
                self._cap = cap
                self._connected = True
                self._consecutive_failures = 0
                self._reconnect_delay = self.config.reconnect_initial_delay
                self.last_error = ""
                logger.info(
                    "Camera %d opened (%dx%d target, backend=%s).",
                    self.config.index,
                    self.config.width,
                    self.config.height,
                    "DSHOW" if backend == cv2.CAP_DSHOW else "ANY",
                )
                return True
            cap.release()

        self._connected = False
        self.last_error = f"Unable to open camera index {self.config.index}."
        self._schedule_reconnect()
        logger.warning("%s Retrying in %.1fs.", self.last_error, self._reconnect_delay)
        return False

    def _schedule_reconnect(self) -> None:
        self._next_reconnect_time = time.monotonic() + self._reconnect_delay
        self._reconnect_delay = min(self._reconnect_delay * 1.8, self.config.reconnect_max_delay)

    def read(self) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Read a frame pair: (display_frame, inference_frame).

        Returns (None, None) when unavailable; handles automatic reconnects internally.
        """
        now = time.monotonic()
        if not self._connected or self._cap is None:
            if now >= self._next_reconnect_time:
                self.open()
            return None, None

        ok, frame = self._cap.read()
        if not ok or frame is None or frame.size == 0:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.config.max_consecutive_failures:
                self.last_error = f"Camera {self.config.index} disconnected after {self._consecutive_failures} failed reads."
                logger.warning(self.last_error)
                self.release()
                self._schedule_reconnect()
            return None, None

        self._consecutive_failures = 0
        if self.config.mirror:
            frame = cv2.flip(frame, 1)

        inference_frame = self._normalizer.normalize(frame)
        return frame, inference_frame

    def release(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._connected = False
