"""Safety & reliability state machine governing when recognized gestures may act.

Protects against accidental triggers via:
  1. Rolling majority-vote stability window.
  2. Deliberate hold timers per gesture.
  3. Latch-until-release for discrete actions (controlled interval for repeatable ones).
  4. Global + per-gesture cooldowns.
  5. Mandatory two-step confirmation for destructive/power actions with:
       - grace delay before confirm is accepted,
       - requirement to release the arming gesture first,
       - explicit confirm gesture (e.g. thumbs_up) and cancel gesture (e.g. open_palm),
       - automatic timeout cancelation,
       - latching after confirm/cancel so the confirm gesture cannot double-fire.
  6. Instant PAUSED <-> ACTIVE toggle via gesture hold or keyboard hotkey.
  7. Immediate safe reset if the camera disconnects.
"""

from __future__ import annotations

from collections import Counter, deque
from typing import Optional

from .actions.registry import ActionRegistry
from .models import (
    UNKNOWN_GESTURE,
    BindingConfig,
    PendingConfirmation,
    SafetyConfig,
    SafetyDecision,
    SystemMode,
)


class SafetyController:
    """Stateful gatekeeper between GestureClassifier output and OS action execution."""

    def __init__(
        self,
        config: SafetyConfig,
        bindings: dict[str, BindingConfig],
        registry: ActionRegistry,
    ) -> None:
        self.config = config
        self.bindings = bindings
        self.registry = registry

        self._mode = SystemMode.ACTIVE if config.enabled_on_start else SystemMode.PAUSED
        self._window: deque[str] = deque(maxlen=config.stability_window)

        self._hold_gesture: str = UNKNOWN_GESTURE
        self._hold_started_at: float = 0.0
        self._last_repeat_at: float = 0.0

        self._latched_gesture: Optional[str] = None
        self._non_latch_frames: int = 0

        self._global_cooldown_until: float = 0.0
        self._gesture_cooldown_until: dict[str, float] = {}

        self._pending: Optional[PendingConfirmation] = None

    @property
    def mode(self) -> SystemMode:
        return self._mode

    @property
    def pending(self) -> Optional[PendingConfirmation]:
        return self._pending

    def _requires_confirmation(self, binding: BindingConfig) -> bool:
        if binding.requires_confirmation is not None:
            return binding.requires_confirmation
        spec = self.registry.get(binding.action)
        return spec.default_requires_confirmation

    def _reset_hold(self) -> None:
        self._hold_gesture = UNKNOWN_GESTURE
        self._hold_started_at = 0.0
        self._last_repeat_at = 0.0

    def _clear_stability_window(self) -> None:
        self._window.clear()
        self._reset_hold()

    def _compute_stable_gesture(self) -> str:
        """Return gesture if it dominates the rolling window above threshold, else UNKNOWN."""
        if len(self._window) < self.config.stability_frames:
            return UNKNOWN_GESTURE

        counts = Counter(g for g in self._window if g != UNKNOWN_GESTURE)
        if not counts:
            return UNKNOWN_GESTURE

        candidate, count = counts.most_common(1)[0]
        if count >= self.config.stability_frames and (count / len(self._window)) >= self.config.stability_ratio:
            return candidate
        return UNKNOWN_GESTURE

    def _update_latch(self, stable_gesture: str) -> bool:
        """Return True if `stable_gesture` is currently latched (must be released first)."""
        if self._latched_gesture is None:
            return False
        if stable_gesture == self._latched_gesture:
            self._non_latch_frames = 0
            return True

        self._non_latch_frames += 1
        if self._non_latch_frames >= self.config.release_frames:
            self._latched_gesture = None
            self._non_latch_frames = 0
            return False
        return True

    def _engage_latch(self, gesture: str) -> None:
        self._latched_gesture = gesture
        self._non_latch_frames = 0
        self._reset_hold()

    # ------------------------------------------------------------------
    # Explicit external overrides (keyboard hotkeys, camera failure)
    # ------------------------------------------------------------------
    def toggle_pause(self, now: float) -> SafetyDecision:
        """Toggle between ACTIVE and PAUSED; cancels any pending confirmation."""
        if self._mode == SystemMode.PAUSED:
            self._mode = SystemMode.ACTIVE
            self._clear_stability_window()
            return SafetyDecision(
                mode=self._mode,
                stable_gesture=UNKNOWN_GESTURE,
                hold_progress=0.0,
                status_text="System RESUMED.",
                mode_changed=True,
                event_message="Gesture control resumed.",
            )

        self._pending = None
        self._mode = SystemMode.PAUSED
        self._clear_stability_window()
        return SafetyDecision(
            mode=self._mode,
            stable_gesture=UNKNOWN_GESTURE,
            hold_progress=0.0,
            status_text="System PAUSED (actions disabled).",
            mode_changed=True,
            event_message="Gesture control paused; pending confirmations cleared.",
        )

    def handle_camera_error(self) -> SafetyDecision:
        """Fail safely when camera disconnects: drop pending confirmation and reset timers."""
        had_pending = self._pending is not None
        self._pending = None
        if self._mode == SystemMode.ARMED:
            self._mode = SystemMode.ACTIVE
        self._clear_stability_window()
        self._latched_gesture = None
        msg = "Camera unavailable — pending action canceled." if had_pending else "Camera unavailable — safe idle."
        return SafetyDecision(
            mode=SystemMode.ERROR,
            stable_gesture=UNKNOWN_GESTURE,
            hold_progress=0.0,
            status_text=msg,
            mode_changed=had_pending,
            event_message=msg if had_pending else "",
        )

    def confirm_now(self, now: float) -> SafetyDecision:
        """Keyboard override (Y/Enter) to approve a currently ARMED action."""
        if self._mode != SystemMode.ARMED or self._pending is None:
            return SafetyDecision(self._mode, UNKNOWN_GESTURE, 0.0, "No pending action to confirm.")
        return self._execute_pending(now, via="keyboard")

    def cancel_now(self, now: float) -> SafetyDecision:
        """Keyboard override (N/Esc) to cancel a currently ARMED action."""
        if self._mode != SystemMode.ARMED or self._pending is None:
            return SafetyDecision(self._mode, UNKNOWN_GESTURE, 0.0, "No pending action to cancel.")
        label = self._pending.action_label
        self._pending = None
        self._mode = SystemMode.ACTIVE
        self._global_cooldown_until = now + self.config.global_cooldown_seconds
        self._clear_stability_window()
        return SafetyDecision(
            mode=self._mode,
            stable_gesture=UNKNOWN_GESTURE,
            hold_progress=0.0,
            status_text=f"Canceled {label}.",
            mode_changed=True,
            event_message=f"Canceled pending action: {label}.",
        )

    # ------------------------------------------------------------------
    # Internal transitions
    # ------------------------------------------------------------------
    def _execute_pending(self, now: float, via: str) -> SafetyDecision:
        pending = self._pending
        assert pending is not None
        self._pending = None
        self._mode = SystemMode.ACTIVE
        self._global_cooldown_until = now + self.config.global_cooldown_seconds
        self._gesture_cooldown_until[pending.gesture] = now + pending.binding.cooldown_seconds
        self._clear_stability_window()
        return SafetyDecision(
            mode=self._mode,
            stable_gesture=UNKNOWN_GESTURE,
            hold_progress=0.0,
            status_text=f"Confirmed {pending.action_label} ({via}).",
            execute_binding=pending.binding,
            mode_changed=True,
            event_message=f"Confirmed {pending.action_label} via {via}.",
        )

    def _handle_pause_gesture(self, stable_gesture: str, now: float) -> Optional[SafetyDecision]:
        if not self.config.pause_gesture or stable_gesture != self.config.pause_gesture:
            return None
        if self._hold_gesture != stable_gesture:
            self._hold_gesture = stable_gesture
            self._hold_started_at = now

        elapsed = now - self._hold_started_at
        progress = min(1.0, elapsed / max(self.config.pause_hold_seconds, 0.1))
        if elapsed >= self.config.pause_hold_seconds:
            self._pending = None
            if self._mode == SystemMode.PAUSED:
                self._mode = SystemMode.ACTIVE
                text = "System RESUMED via gesture."
            else:
                self._mode = SystemMode.PAUSED
                text = "System PAUSED via gesture."
            self._engage_latch(stable_gesture)
            self._global_cooldown_until = now + self.config.global_cooldown_seconds
            return SafetyDecision(
                mode=self._mode,
                stable_gesture=stable_gesture,
                hold_progress=1.0,
                status_text=text,
                mode_changed=True,
                event_message=text,
            )

        action_word = "RESUME" if self._mode == SystemMode.PAUSED else "PAUSE"
        return SafetyDecision(
            mode=self._mode,
            stable_gesture=stable_gesture,
            hold_progress=progress,
            status_text=f"Hold {stable_gesture} to {action_word} ({progress * 100:.0f}%)",
            pending=self._pending,
        )

    def _handle_armed(self, stable_gesture: str, now: float) -> SafetyDecision:
        pending = self._pending
        if pending is None:
            self._mode = SystemMode.ACTIVE
            return SafetyDecision(self._mode, stable_gesture, 0.0, "Ready.")

        if now >= pending.expires_at:
            label = pending.action_label
            self._pending = None
            self._mode = SystemMode.ACTIVE
            self._reset_hold()
            return SafetyDecision(
                mode=self._mode,
                stable_gesture=stable_gesture,
                hold_progress=0.0,
                status_text=f"Timed out — canceled {label}.",
                mode_changed=True,
                event_message=f"Confirmation timeout: canceled {label}.",
            )

        remaining = max(0.0, pending.expires_at - now)

        # Require the user to release the original arming gesture at least briefly
        if pending.requires_release_first and not pending.released_source_gesture:
            if stable_gesture != pending.gesture:
                pending = PendingConfirmation(
                    gesture=pending.gesture,
                    binding=pending.binding,
                    action_label=pending.action_label,
                    risk_level=pending.risk_level,
                    armed_at=pending.armed_at,
                    expires_at=pending.expires_at,
                    requires_release_first=True,
                    released_source_gesture=True,
                )
                self._pending = pending
            else:
                return SafetyDecision(
                    mode=SystemMode.ARMED,
                    stable_gesture=stable_gesture,
                    hold_progress=0.0,
                    status_text=f"Release {pending.gesture} to confirm/cancel ({remaining:.1f}s)",
                    pending=pending,
                )

        # Grace delay prevents instant double-triggering
        if (now - pending.armed_at) < self.config.confirm_delay_seconds:
            return SafetyDecision(
                mode=SystemMode.ARMED,
                stable_gesture=stable_gesture,
                hold_progress=0.0,
                status_text=f"ARMED: {pending.action_label} ({remaining:.1f}s)",
                pending=pending,
            )

        # Cancel gesture takes priority
        if stable_gesture == self.config.cancel_gesture:
            if self._hold_gesture != stable_gesture:
                self._hold_gesture = stable_gesture
                self._hold_started_at = now
            elapsed = now - self._hold_started_at
            progress = min(1.0, elapsed / max(self.config.cancel_hold_seconds, 0.1))
            if elapsed >= self.config.cancel_hold_seconds:
                label = pending.action_label
                self._pending = None
                self._mode = SystemMode.ACTIVE
                self._engage_latch(stable_gesture)
                self._global_cooldown_until = now + self.config.global_cooldown_seconds
                return SafetyDecision(
                    mode=self._mode,
                    stable_gesture=stable_gesture,
                    hold_progress=1.0,
                    status_text=f"Canceled {label}.",
                    mode_changed=True,
                    event_message=f"Canceled {label} via {stable_gesture}.",
                )
            return SafetyDecision(
                mode=SystemMode.ARMED,
                stable_gesture=stable_gesture,
                hold_progress=progress,
                status_text=f"Canceling {pending.action_label}... ({remaining:.1f}s)",
                pending=pending,
            )

        # Confirm gesture approves execution
        if stable_gesture == self.config.confirm_gesture:
            if self._hold_gesture != stable_gesture:
                self._hold_gesture = stable_gesture
                self._hold_started_at = now
            elapsed = now - self._hold_started_at
            progress = min(1.0, elapsed / max(self.config.confirm_hold_seconds, 0.1))
            if elapsed >= self.config.confirm_hold_seconds:
                decision = self._execute_pending(now, via=stable_gesture)
                # Latch the confirm gesture so it cannot also fire its ACTIVE binding (e.g. play/pause)
                self._engage_latch(stable_gesture)
                return decision
            return SafetyDecision(
                mode=SystemMode.ARMED,
                stable_gesture=stable_gesture,
                hold_progress=progress,
                status_text=f"Confirming {pending.action_label}... ({remaining:.1f}s)",
                pending=pending,
            )

        self._reset_hold()
        return SafetyDecision(
            mode=SystemMode.ARMED,
            stable_gesture=stable_gesture,
            hold_progress=0.0,
            status_text=(
                f"ARMED: {pending.action_label} | "
                f"{self.config.confirm_gesture}=CONFIRM  {self.config.cancel_gesture}=CANCEL ({remaining:.1f}s)"
            ),
            pending=pending,
        )

    # ------------------------------------------------------------------
    # Per-frame update
    # ------------------------------------------------------------------
    def update(self, raw_gesture: str, now: float) -> SafetyDecision:
        """Advance the safety state machine by one classified frame."""
        raw = raw_gesture or UNKNOWN_GESTURE
        self._window.append(raw)
        stable_gesture = self._compute_stable_gesture()

        # Check latch against raw gesture so a freshly cleared stability window
        # never prematurely clears the latch while the user is still holding the pose.
        if self._update_latch(raw):
            return SafetyDecision(
                mode=self._mode,
                stable_gesture=stable_gesture,
                hold_progress=0.0,
                status_text=f"Release {self._latched_gesture} before re-triggering.",
                pending=self._pending,
            )

        # Pause/resume gesture works in every mode (including PAUSED and ARMED)
        pause_decision = self._handle_pause_gesture(stable_gesture, now)
        if pause_decision is not None:
            return pause_decision

        if self._mode == SystemMode.PAUSED:
            self._reset_hold()
            return SafetyDecision(
                mode=SystemMode.PAUSED,
                stable_gesture=stable_gesture,
                hold_progress=0.0,
                status_text=f"PAUSED — hold {self.config.pause_gesture} or press P to resume.",
            )

        if self._mode == SystemMode.ARMED:
            return self._handle_armed(stable_gesture, now)

        # ACTIVE mode
        if stable_gesture == UNKNOWN_GESTURE:
            self._reset_hold()
            return SafetyDecision(
                mode=SystemMode.ACTIVE,
                stable_gesture=UNKNOWN_GESTURE,
                hold_progress=0.0,
                status_text="Ready — show a gesture.",
            )

        binding = self.bindings.get(stable_gesture)
        if binding is None or not binding.enabled:
            self._reset_hold()
            return SafetyDecision(
                mode=SystemMode.ACTIVE,
                stable_gesture=stable_gesture,
                hold_progress=0.0,
                status_text=f"{stable_gesture} (no active binding)",
            )

        # Cooldown checks
        if now < self._global_cooldown_until:
            return SafetyDecision(
                mode=SystemMode.ACTIVE,
                stable_gesture=stable_gesture,
                hold_progress=0.0,
                status_text="Cooldown...",
            )
        if not binding.repeatable and now < self._gesture_cooldown_until.get(stable_gesture, 0.0):
            return SafetyDecision(
                mode=SystemMode.ACTIVE,
                stable_gesture=stable_gesture,
                hold_progress=0.0,
                status_text=f"{stable_gesture} cooling down...",
            )

        # Hold timer tracking
        if self._hold_gesture != stable_gesture:
            self._hold_gesture = stable_gesture
            self._hold_started_at = now
            self._last_repeat_at = 0.0

        spec = self.registry.get(binding.action)
        elapsed = now - self._hold_started_at

        # Repeatable continuous actions (e.g. volume up/down)
        if binding.repeatable and not self._requires_confirmation(binding):
            if elapsed < binding.hold_seconds:
                progress = elapsed / max(binding.hold_seconds, 0.05)
                return SafetyDecision(
                    mode=SystemMode.ACTIVE,
                    stable_gesture=stable_gesture,
                    hold_progress=progress,
                    status_text=f"Holding {stable_gesture} -> {spec.label} ({progress * 100:.0f}%)",
                )
            if self._last_repeat_at == 0.0 or (now - self._last_repeat_at) >= binding.repeat_interval_seconds:
                self._last_repeat_at = now
                self._gesture_cooldown_until[stable_gesture] = now + binding.cooldown_seconds
                return SafetyDecision(
                    mode=SystemMode.ACTIVE,
                    stable_gesture=stable_gesture,
                    hold_progress=1.0,
                    status_text=f"Repeating {spec.label}",
                    execute_binding=binding,
                )
            return SafetyDecision(
                mode=SystemMode.ACTIVE,
                stable_gesture=stable_gesture,
                hold_progress=1.0,
                status_text=f"Holding {spec.label}",
            )

        # Discrete action (either immediate or armed for confirmation)
        progress = min(1.0, elapsed / max(binding.hold_seconds, 0.05))
        if elapsed < binding.hold_seconds:
            tag = " [confirm]" if self._requires_confirmation(binding) else ""
            return SafetyDecision(
                mode=SystemMode.ACTIVE,
                stable_gesture=stable_gesture,
                hold_progress=progress,
                status_text=f"{stable_gesture} -> {spec.label}{tag} ({progress * 100:.0f}%)",
            )

        if self._requires_confirmation(binding):
            self._pending = PendingConfirmation(
                gesture=stable_gesture,
                binding=binding,
                action_label=spec.label,
                risk_level=spec.risk_level,
                armed_at=now,
                expires_at=now + self.config.confirm_timeout_seconds,
                requires_release_first=True,
                released_source_gesture=False,
            )
            self._mode = SystemMode.ARMED
            self._reset_hold()
            return SafetyDecision(
                mode=SystemMode.ARMED,
                stable_gesture=stable_gesture,
                hold_progress=0.0,
                status_text=(
                    f"ARMED: {spec.label} | "
                    f"{self.config.confirm_gesture}=CONFIRM  {self.config.cancel_gesture}=CANCEL"
                ),
                pending=self._pending,
                mode_changed=True,
                event_message=f"Armed confirmation for {spec.label} (risk={spec.risk_level.value}).",
            )

        self._engage_latch(stable_gesture)
        self._global_cooldown_until = now + self.config.global_cooldown_seconds
        self._gesture_cooldown_until[stable_gesture] = now + binding.cooldown_seconds
        return SafetyDecision(
            mode=SystemMode.ACTIVE,
            stable_gesture=stable_gesture,
            hold_progress=1.0,
            status_text=f"Triggered {spec.label}",
            execute_binding=binding,
            event_message=f"Triggered {spec.label} from {stable_gesture}.",
        )
