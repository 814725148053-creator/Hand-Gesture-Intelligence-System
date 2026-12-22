"""Abstract interface for OS-specific desktop actions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from ..models import ActionResult


class OSActionBackend(ABC):
    """Contract implemented by platform backends (Windows, fallback, etc.)."""

    def __init__(self, shutdown_grace_seconds: int = 10) -> None:
        self.shutdown_grace_seconds = max(5, int(shutdown_grace_seconds))
        self.protected_window_titles: set[str] = set()
        self.protected_pids: set[int] = set()

    def register_protected_window(self, title: str, pid: Optional[int] = None) -> None:
        """Prevent close/minimize actions from targeting our own HUD window."""
        if title:
            self.protected_window_titles.add(title.strip().lower())
        if pid is not None:
            self.protected_pids.add(int(pid))

    @abstractmethod
    def shutdown_pc(self) -> ActionResult: ...

    @abstractmethod
    def restart_pc(self) -> ActionResult: ...

    @abstractmethod
    def abort_shutdown(self) -> ActionResult: ...

    @abstractmethod
    def sleep_pc(self) -> ActionResult: ...

    @abstractmethod
    def lock_screen(self) -> ActionResult: ...

    @abstractmethod
    def launch_app(self, command: str, args: list[str] | None = None, name: str = "") -> ActionResult: ...

    @abstractmethod
    def close_active_app(self) -> ActionResult: ...

    @abstractmethod
    def minimize_window(self) -> ActionResult: ...

    @abstractmethod
    def maximize_window(self) -> ActionResult: ...

    @abstractmethod
    def show_desktop(self) -> ActionResult: ...

    @abstractmethod
    def switch_window(self) -> ActionResult: ...

    @abstractmethod
    def volume_up(self, steps: int = 2) -> ActionResult: ...

    @abstractmethod
    def volume_down(self, steps: int = 2) -> ActionResult: ...

    @abstractmethod
    def mute_toggle(self) -> ActionResult: ...

    @abstractmethod
    def media_play_pause(self) -> ActionResult: ...

    @abstractmethod
    def media_next(self) -> ActionResult: ...

    @abstractmethod
    def media_prev(self) -> ActionResult: ...

    @abstractmethod
    def screenshot(self) -> ActionResult: ...

    @abstractmethod
    def toggle_fullscreen(self) -> ActionResult: ...


class NoOpFallbackBackend(OSActionBackend):
    """Safe non-Windows fallback that refuses OS mutations without crashing."""

    def __init__(self, platform_name: str, shutdown_grace_seconds: int = 10) -> None:
        super().__init__(shutdown_grace_seconds=shutdown_grace_seconds)
        self.platform_name = platform_name

    def _unsupported(self, action_name: str) -> ActionResult:
        return ActionResult(
            success=False,
            message=f"Action '{action_name}' is not implemented for platform '{self.platform_name}'.",
        )

    def shutdown_pc(self) -> ActionResult:
        return self._unsupported("shutdown_pc")

    def restart_pc(self) -> ActionResult:
        return self._unsupported("restart_pc")

    def abort_shutdown(self) -> ActionResult:
        return self._unsupported("abort_shutdown")

    def sleep_pc(self) -> ActionResult:
        return self._unsupported("sleep_pc")

    def lock_screen(self) -> ActionResult:
        return self._unsupported("lock_screen")

    def launch_app(self, command: str, args: list[str] | None = None, name: str = "") -> ActionResult:
        return self._unsupported(f"launch_app({name or command})")

    def close_active_app(self) -> ActionResult:
        return self._unsupported("close_active_app")

    def minimize_window(self) -> ActionResult:
        return self._unsupported("minimize_window")

    def maximize_window(self) -> ActionResult:
        return self._unsupported("maximize_window")

    def show_desktop(self) -> ActionResult:
        return self._unsupported("show_desktop")

    def switch_window(self) -> ActionResult:
        return self._unsupported("switch_window")

    def volume_up(self, steps: int = 2) -> ActionResult:
        return self._unsupported("volume_up")

    def volume_down(self, steps: int = 2) -> ActionResult:
        return self._unsupported("volume_down")

    def mute_toggle(self) -> ActionResult:
        return self._unsupported("mute_toggle")

    def media_play_pause(self) -> ActionResult:
        return self._unsupported("media_play_pause")

    def media_next(self) -> ActionResult:
        return self._unsupported("media_next")

    def media_prev(self) -> ActionResult:
        return self._unsupported("media_prev")

    def screenshot(self) -> ActionResult:
        return self._unsupported("screenshot")

    def toggle_fullscreen(self) -> ActionResult:
        return self._unsupported("toggle_fullscreen")
