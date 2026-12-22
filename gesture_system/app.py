"""Main application controller wiring camera, tracker, classifier, safety, actions, and HUD."""

from __future__ import annotations

import logging
import time
from typing import Optional

import cv2

from .actions.registry import ActionRegistry, create_default_backend
from .camera import ResilientCamera
from .classifier import GestureClassifier
from .hud import HudRenderer
from .models import AppConfig, SafetyDecision
from .safety import SafetyController
from .tracker import HandTracker

logger = logging.getLogger(__name__)


class GestureControlApp:
    """Runs the real-time gesture recognition and safe desktop control loop."""

    def __init__(
        self,
        config: AppConfig,
        registry: ActionRegistry,
        dry_run_override: Optional[bool] = None,
        headless: bool = False,
    ) -> None:
        self.config = config
        self.registry = registry
        self.dry_run = config.safety.dry_run if dry_run_override is None else dry_run_override
        self.headless = headless or (not config.hud.show_window)

        self.camera = ResilientCamera(config.camera)
        self.tracker = HandTracker(config.tracking)
        self.classifier = GestureClassifier(config.classifier, config.gestures.values())
        self.safety = SafetyController(config.safety, config.bindings, registry)
        self.backend = create_default_backend(config.safety.shutdown_grace_seconds)
        self.backend.register_protected_window(config.hud.window_title)
        self.hud = HudRenderer(config.hud, config.safety)

    def _execute_if_requested(self, decision: SafetyDecision) -> None:
        if decision.event_message:
            logger.info("[SAFETY] %s", decision.event_message)
        if decision.execute_binding is None:
            return

        binding = decision.execute_binding
        result = self.registry.execute(
            action_id=binding.action,
            backend=self.backend,
            params=binding.params,
            dry_run=self.dry_run,
        )
        self.hud.show_toast(result.message, success=result.success)

    def _handle_key(self, key: int, now: float) -> bool:
        """Process HUD keyboard controls. Returns False to quit cleanly."""
        if key == -1:
            return True
        ch = key & 0xFF
        if ch in (ord("q"), ord("Q")):
            logger.info("Quit requested by user.")
            return False
        if ch in (ord("p"), ord("P"), ord(" ")):
            decision = self.safety.toggle_pause(now)
            self._execute_if_requested(decision)
            self.hud.show_toast(decision.status_text, success=True)
        elif ch in (ord("y"), ord("Y"), 13):  # Enter
            decision = self.safety.confirm_now(now)
            self._execute_if_requested(decision)
        elif ch in (ord("n"), ord("N"), 27):  # Esc
            decision = self.safety.cancel_now(now)
            self._execute_if_requested(decision)
        return True

    def run(self) -> int:
        logger.info(
            "Starting Gesture Control (backend=%s, dry_run=%s, mode=%s, headless=%s).",
            self.tracker.backend_name,
            self.dry_run,
            self.safety.mode.value,
            self.headless,
        )
        if self.dry_run:
            logger.warning(
                "DRY RUN mode is active: actions will be logged instead of executed. "
                "Use --live or set safety.dry_run: false in config.yaml to enable real OS control."
            )

        self.camera.open()
        prev_time = time.monotonic()
        fps = 0.0

        try:
            while True:
                now = time.monotonic()
                dt = max(now - prev_time, 1e-6)
                prev_time = now
                fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else (1.0 / dt)

                display_frame, inference_frame = self.camera.read()
                if display_frame is None or inference_frame is None:
                    self.tracker.reset_smoothing()
                    decision = self.safety.handle_camera_error()
                    self._execute_if_requested(decision)
                    if not self.headless:
                        blank = self.hud.render_disconnected(
                            self.config.camera.width,
                            self.config.camera.height,
                            self.camera.last_error,
                        )
                        cv2.imshow(self.config.hud.window_title, blank)
                        if not self._handle_key(cv2.waitKey(30), now):
                            break
                    else:
                        time.sleep(0.1)
                    continue

                hand = self.tracker.detect(inference_frame)
                gesture = self.classifier.classify(hand)
                decision = self.safety.update(gesture.name, now)
                self._execute_if_requested(decision)

                if not self.headless:
                    canvas = self.hud.render(
                        display_frame,
                        hand=hand,
                        gesture=gesture,
                        decision=decision,
                        fps=fps,
                        dry_run=self.dry_run,
                    )
                    cv2.imshow(self.config.hud.window_title, canvas)
                    if not self._handle_key(cv2.waitKey(1), now):
                        break
        except KeyboardInterrupt:
            logger.info("Interrupted by user (Ctrl+C).")
        finally:
            self.camera.release()
            self.tracker.close()
            if not self.headless:
                cv2.destroyAllWindows()
            logger.info("Gesture Control shut down cleanly.")

        return 0
