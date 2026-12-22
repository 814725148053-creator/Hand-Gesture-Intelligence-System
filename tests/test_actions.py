"""Unit tests for ActionRegistry execution, dry-run protection, and error handling."""

from __future__ import annotations

from gesture_system.actions import NoOpFallbackBackend, create_default_registry
from gesture_system.models import ActionResult


class _StubBackend(NoOpFallbackBackend):
    def __init__(self) -> None:
        super().__init__(platform_name="stub")
        self.calls: list[tuple[str, object]] = []

    def launch_app(self, command: str, args: list[str] | None = None, name: str = "") -> ActionResult:
        self.calls.append(("launch_app", (command, args, name)))
        return ActionResult(True, f"launched {name}")

    def volume_up(self, steps: int = 2) -> ActionResult:
        self.calls.append(("volume_up", steps))
        return ActionResult(True, f"+{steps}")

    def shutdown_pc(self) -> ActionResult:
        self.calls.append(("shutdown_pc", None))
        return ActionResult(True, "shutdown")


def test_dry_run_never_calls_backend() -> None:
    reg = create_default_registry()
    backend = _StubBackend()
    res = reg.execute("shutdown_pc", backend, dry_run=True)
    assert res.success is True
    assert res.dry_run is True
    assert backend.calls == []


def test_live_mode_forwards_params() -> None:
    reg = create_default_registry()
    backend = _StubBackend()
    res = reg.execute(
        "launch_app",
        backend,
        params={"command": "notepad.exe", "args": [], "name": "Notepad"},
        dry_run=False,
    )
    assert res.success is True
    assert backend.calls == [("launch_app", ("notepad.exe", [], "Notepad"))]

    res2 = reg.execute("volume_up", backend, params={"steps": 4}, dry_run=False)
    assert res2.success is True
    assert backend.calls[-1] == ("volume_up", 4)


def test_unknown_action_blocked_safely() -> None:
    reg = create_default_registry()
    backend = _StubBackend()
    res = reg.execute("delete_system32", backend, dry_run=False)
    assert res.success is False
    assert "Unregistered" in res.message
