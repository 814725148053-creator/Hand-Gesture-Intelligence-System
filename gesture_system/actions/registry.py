"""Declarative registry mapping action IDs to handlers, risk levels, and safety defaults."""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import Any, Callable

from ..models import ActionResult, RiskLevel
from .base import NoOpFallbackBackend, OSActionBackend

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ActionSpec:
    """Metadata and execution handler for a single desktop action."""

    action_id: str
    label: str
    description: str
    risk_level: RiskLevel
    default_requires_confirmation: bool
    handler: Callable[[OSActionBackend, dict[str, Any]], ActionResult]


class ActionRegistry:
    """Central catalog of permitted desktop actions."""

    def __init__(self) -> None:
        self._specs: dict[str, ActionSpec] = {}

    def register(self, spec: ActionSpec) -> None:
        if spec.action_id in self._specs:
            raise ValueError(f"Action '{spec.action_id}' is already registered.")
        self._specs[spec.action_id] = spec

    def has(self, action_id: str) -> bool:
        return action_id in self._specs

    def get(self, action_id: str) -> ActionSpec:
        if action_id not in self._specs:
            raise KeyError(f"Unknown action ID: '{action_id}'.")
        return self._specs[action_id]

    def list_specs(self) -> list[ActionSpec]:
        return sorted(self._specs.values(), key=lambda s: (s.risk_level.value, s.action_id))

    def execute(
        self,
        action_id: str,
        backend: OSActionBackend,
        params: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> ActionResult:
        """Execute a registered action safely, honoring dry-run mode."""
        if action_id not in self._specs:
            return ActionResult(False, f"Unregistered action blocked: '{action_id}'.", dry_run=dry_run)

        spec = self._specs[action_id]
        safe_params = dict(params or {})

        if dry_run:
            param_str = f" params={safe_params}" if safe_params else ""
            msg = f"[DRY RUN] Would execute {spec.label} ({action_id}){param_str}"
            logger.info(msg)
            return ActionResult(True, msg, dry_run=True)

        try:
            result = spec.handler(backend, safe_params)
        except Exception as exc:  # Defensive boundary so bad OS calls never crash the loop
            logger.exception("Action '%s' raised an unexpected error", action_id)
            return ActionResult(False, f"Action '{action_id}' failed: {exc}", dry_run=False)

        log_fn = logger.info if result.success else logger.warning
        log_fn("Action %s -> %s", action_id, result.message)
        return result


def create_default_backend(shutdown_grace_seconds: int = 10) -> OSActionBackend:
    """Instantiate the appropriate OS backend for the current host."""
    if sys.platform == "win32":
        from .windows_backend import WindowsActionBackend

        return WindowsActionBackend(shutdown_grace_seconds=shutdown_grace_seconds)
    logger.warning(
        "Platform '%s' does not have a native backend yet; using safe NoOp fallback.",
        sys.platform,
    )
    return NoOpFallbackBackend(sys.platform, shutdown_grace_seconds=shutdown_grace_seconds)


def create_default_registry() -> ActionRegistry:
    """Populate all built-in desktop, media, app, and power actions."""
    reg = ActionRegistry()

    specs = [
        # --- Power (destructive / disruptive) ---
        ActionSpec(
            action_id="shutdown_pc",
            label="SHUT DOWN PC",
            description="Schedule a graceful OS shutdown after the configured grace period.",
            risk_level=RiskLevel.CRITICAL,
            default_requires_confirmation=True,
            handler=lambda b, p: b.shutdown_pc(),
        ),
        ActionSpec(
            action_id="restart_pc",
            label="RESTART PC",
            description="Schedule a graceful OS restart after the configured grace period.",
            risk_level=RiskLevel.CRITICAL,
            default_requires_confirmation=True,
            handler=lambda b, p: b.restart_pc(),
        ),
        ActionSpec(
            action_id="abort_shutdown",
            label="ABORT SHUTDOWN",
            description="Cancel a pending scheduled shutdown or restart.",
            risk_level=RiskLevel.LOW,
            default_requires_confirmation=False,
            handler=lambda b, p: b.abort_shutdown(),
        ),
        ActionSpec(
            action_id="sleep_pc",
            label="SLEEP PC",
            description="Suspend the computer to low-power sleep mode.",
            risk_level=RiskLevel.HIGH,
            default_requires_confirmation=True,
            handler=lambda b, p: b.sleep_pc(),
        ),
        ActionSpec(
            action_id="lock_screen",
            label="LOCK SCREEN",
            description="Lock the current user session.",
            risk_level=RiskLevel.MEDIUM,
            default_requires_confirmation=True,
            handler=lambda b, p: b.lock_screen(),
        ),
        # --- Applications ---
        ActionSpec(
            action_id="launch_app",
            label="LAUNCH APP",
            description="Launch an application using params: command (str), args (list), name (str).",
            risk_level=RiskLevel.LOW,
            default_requires_confirmation=False,
            handler=lambda b, p: b.launch_app(
                command=str(p.get("command", "")),
                args=list(p.get("args", [])),
                name=str(p.get("name", "")),
            ),
        ),
        ActionSpec(
            action_id="close_active_app",
            label="CLOSE ACTIVE APP",
            description="Send a graceful close signal (WM_CLOSE) to the active window.",
            risk_level=RiskLevel.HIGH,
            default_requires_confirmation=True,
            handler=lambda b, p: b.close_active_app(),
        ),
        # --- Window management ---
        ActionSpec(
            action_id="minimize_window",
            label="MINIMIZE WINDOW",
            description="Minimize the active foreground window.",
            risk_level=RiskLevel.LOW,
            default_requires_confirmation=False,
            handler=lambda b, p: b.minimize_window(),
        ),
        ActionSpec(
            action_id="maximize_window",
            label="MAXIMIZE WINDOW",
            description="Maximize the active foreground window.",
            risk_level=RiskLevel.LOW,
            default_requires_confirmation=False,
            handler=lambda b, p: b.maximize_window(),
        ),
        ActionSpec(
            action_id="show_desktop",
            label="SHOW DESKTOP",
            description="Toggle minimizing all windows to reveal the desktop (Win+D).",
            risk_level=RiskLevel.LOW,
            default_requires_confirmation=False,
            handler=lambda b, p: b.show_desktop(),
        ),
        ActionSpec(
            action_id="switch_window",
            label="SWITCH WINDOW",
            description="Switch to the previous active window (Alt+Tab).",
            risk_level=RiskLevel.LOW,
            default_requires_confirmation=False,
            handler=lambda b, p: b.switch_window(),
        ),
        # --- Audio & Media ---
        ActionSpec(
            action_id="volume_up",
            label="VOLUME UP",
            description="Increase system volume (params: steps=2).",
            risk_level=RiskLevel.LOW,
            default_requires_confirmation=False,
            handler=lambda b, p: b.volume_up(steps=int(p.get("steps", 2))),
        ),
        ActionSpec(
            action_id="volume_down",
            label="VOLUME DOWN",
            description="Decrease system volume (params: steps=2).",
            risk_level=RiskLevel.LOW,
            default_requires_confirmation=False,
            handler=lambda b, p: b.volume_down(steps=int(p.get("steps", 2))),
        ),
        ActionSpec(
            action_id="mute_toggle",
            label="MUTE TOGGLE",
            description="Mute or unmute system audio.",
            risk_level=RiskLevel.LOW,
            default_requires_confirmation=False,
            handler=lambda b, p: b.mute_toggle(),
        ),
        ActionSpec(
            action_id="media_play_pause",
            label="PLAY / PAUSE",
            description="Toggle media playback.",
            risk_level=RiskLevel.LOW,
            default_requires_confirmation=False,
            handler=lambda b, p: b.media_play_pause(),
        ),
        ActionSpec(
            action_id="media_next",
            label="NEXT TRACK",
            description="Skip to the next media track.",
            risk_level=RiskLevel.LOW,
            default_requires_confirmation=False,
            handler=lambda b, p: b.media_next(),
        ),
        ActionSpec(
            action_id="media_prev",
            label="PREVIOUS TRACK",
            description="Return to the previous media track.",
            risk_level=RiskLevel.LOW,
            default_requires_confirmation=False,
            handler=lambda b, p: b.media_prev(),
        ),
        # --- Utilities ---
        ActionSpec(
            action_id="screenshot",
            label="SCREENSHOT",
            description="Trigger the Windows snipping overlay (Win+Shift+S).",
            risk_level=RiskLevel.LOW,
            default_requires_confirmation=False,
            handler=lambda b, p: b.screenshot(),
        ),
        ActionSpec(
            action_id="toggle_fullscreen",
            label="FULLSCREEN",
            description="Toggle fullscreen mode in the active application (F11).",
            risk_level=RiskLevel.LOW,
            default_requires_confirmation=False,
            handler=lambda b, p: b.toggle_fullscreen(),
        ),
    ]

    for spec in specs:
        reg.register(spec)
    return reg
