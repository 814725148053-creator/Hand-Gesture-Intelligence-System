"""Native Windows 10/11 OS action backend using ctypes, SendInput, and safe subprocess."""

from __future__ import annotations

import ctypes
import logging
import os
import shutil
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path
from typing import Sequence

from ..models import ActionResult
from .base import OSActionBackend

logger = logging.getLogger(__name__)

# Win32 constants
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_EXTENDEDKEY = 0x0001

WM_CLOSE = 0x0010
SW_MINIMIZE = 6
SW_MAXIMIZE = 3

DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200

# Virtual-Key codes
VK_TAB = 0x09
VK_SHIFT = 0x10
VK_MENU = 0x12  # Alt
VK_LWIN = 0x5B
VK_D = 0x44
VK_S = 0x53
VK_F11 = 0x7A
VK_VOLUME_MUTE = 0xAD
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_PLAY_PAUSE = 0xB3

EXTENDED_VKS = {
    VK_LWIN,
    VK_VOLUME_MUTE,
    VK_VOLUME_DOWN,
    VK_VOLUME_UP,
    VK_MEDIA_NEXT_TRACK,
    VK_MEDIA_PREV_TRACK,
    VK_MEDIA_PLAY_PAUSE,
}

# Critical Windows shell classes that must never receive WM_CLOSE / minimize
PROTECTED_WINDOW_CLASSES = {
    "shell_traywnd",
    "shell_secondarytraywnd",
    "progman",
    "workerw",
    "windows.ui.core.corewindow",
}


if sys.platform == "win32":
    ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("ki", _KEYBDINPUT),
            ("mi", _MOUSEINPUT),
            ("hi", _HARDWAREINPUT),
        ]

    class _INPUT(ctypes.Structure):
        _anonymous_ = ("union",)
        _fields_ = [
            ("type", wintypes.DWORD),
            ("union", _INPUT_UNION),
        ]


class WindowsActionBackend(OSActionBackend):
    """Implements desktop controls via native Windows APIs (zero shell=True calls)."""

    def __init__(self, shutdown_grace_seconds: int = 10) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsActionBackend can only be used on Windows.")
        super().__init__(shutdown_grace_seconds=shutdown_grace_seconds)
        self._user32 = ctypes.windll.user32
        self._powrprof = ctypes.windll.powrprof

        # Also protect our own Python process PID
        self.protected_pids.add(os.getpid())

    # ------------------------------------------------------------------
    # Low-level Win32 helpers
    # ------------------------------------------------------------------
    def _send_key_combo(self, vk_codes: Sequence[int]) -> None:
        """Press keys in order, then release them in reverse order via SendInput."""
        events: list[_INPUT] = []
        for vk in vk_codes:
            flags = KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0
            events.append(_INPUT(type=INPUT_KEYBOARD, ki=_KEYBDINPUT(vk, 0, flags, 0, 0)))
        for vk in reversed(vk_codes):
            flags = KEYEVENTF_KEYUP | (KEYEVENTF_EXTENDEDKEY if vk in EXTENDED_VKS else 0)
            events.append(_INPUT(type=INPUT_KEYBOARD, ki=_KEYBDINPUT(vk, 0, flags, 0, 0)))

        array = (_INPUT * len(events))(*events)
        sent = self._user32.SendInput(len(events), ctypes.byref(array), ctypes.sizeof(_INPUT))
        if sent != len(events):
            raise OSError(f"SendInput sent {sent}/{len(events)} events (target window may be elevated).")

    def _get_window_info(self, hwnd: int) -> tuple[str, str, int]:
        """Return (title, class_name, pid) for a window handle."""
        title_len = self._user32.GetWindowTextLengthW(hwnd)
        title_buf = ctypes.create_unicode_buffer(title_len + 1)
        self._user32.GetWindowTextW(hwnd, title_buf, title_len + 1)

        class_buf = ctypes.create_unicode_buffer(256)
        self._user32.GetClassNameW(hwnd, class_buf, 256)

        pid = wintypes.DWORD(0)
        self._user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return title_buf.value, class_buf.value, int(pid.value)

    def _get_safe_foreground_window(self) -> tuple[int, str] | tuple[None, str]:
        """Return (hwnd, title) only if it is safe to close/minimize."""
        hwnd = self._user32.GetForegroundWindow()
        if not hwnd:
            return None, "No active foreground window."

        title, class_name, pid = self._get_window_info(hwnd)
        if pid in self.protected_pids:
            return None, "Refusing to act on the Gesture Control window itself."
        if title.strip().lower() in self.protected_window_titles:
            return None, "Refusing to act on a protected window."
        if class_name.strip().lower() in PROTECTED_WINDOW_CLASSES:
            return None, f"Refusing to act on Windows shell ({class_name})."
        return hwnd, title or "(untitled window)"

    # ------------------------------------------------------------------
    # Power actions
    # ------------------------------------------------------------------
    def shutdown_pc(self) -> ActionResult:
        try:
            subprocess.run(
                [
                    "shutdown",
                    "/s",
                    "/t",
                    str(self.shutdown_grace_seconds),
                    "/c",
                    "Gesture Control: shutting down (run 'shutdown /a' to abort).",
                ],
                check=True,
                shell=False,
                capture_output=True,
                text=True,
            )
            return ActionResult(
                True,
                f"Shutdown scheduled in {self.shutdown_grace_seconds}s (run 'shutdown /a' to abort).",
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            return ActionResult(False, f"Shutdown failed: {exc}")

    def restart_pc(self) -> ActionResult:
        try:
            subprocess.run(
                [
                    "shutdown",
                    "/r",
                    "/t",
                    str(self.shutdown_grace_seconds),
                    "/c",
                    "Gesture Control: restarting (run 'shutdown /a' to abort).",
                ],
                check=True,
                shell=False,
                capture_output=True,
                text=True,
            )
            return ActionResult(
                True,
                f"Restart scheduled in {self.shutdown_grace_seconds}s (run 'shutdown /a' to abort).",
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            return ActionResult(False, f"Restart failed: {exc}")

    def abort_shutdown(self) -> ActionResult:
        try:
            result = subprocess.run(
                ["shutdown", "/a"],
                shell=False,
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                return ActionResult(True, "Pending shutdown/restart aborted.")
            return ActionResult(False, result.stderr.strip() or "No shutdown was pending.")
        except OSError as exc:
            return ActionResult(False, f"Abort shutdown failed: {exc}")

    def sleep_pc(self) -> ActionResult:
        try:
            # SetSuspendState(bHibernate=False, bForce=False, bWakeupEventsDisabled=False)
            ok = bool(self._powrprof.SetSuspendState(0, 0, 0))
            if ok:
                return ActionResult(True, "System entering sleep mode.")
            return ActionResult(False, "Windows declined sleep request (check power settings/permissions).")
        except OSError as exc:
            return ActionResult(False, f"Sleep failed: {exc}")

    def lock_screen(self) -> ActionResult:
        try:
            ok = bool(self._user32.LockWorkStation())
            if ok:
                return ActionResult(True, "Workstation locked.")
            return ActionResult(False, "LockWorkStation returned False.")
        except OSError as exc:
            return ActionResult(False, f"Lock failed: {exc}")

    # ------------------------------------------------------------------
    # Application launch & close
    # ------------------------------------------------------------------
    def launch_app(self, command: str, args: list[str] | None = None, name: str = "") -> ActionResult:
        if not command or not isinstance(command, str):
            return ActionResult(False, "launch_app requires a non-empty 'command'.")

        resolved = shutil.which(command)
        cmd_path = Path(command)
        if resolved is None and not cmd_path.exists():
            return ActionResult(False, f"Executable not found: {command}")

        exe = resolved if resolved is not None else str(cmd_path)
        argv = [exe] + [str(a) for a in (args or [])]
        label = name or cmd_path.stem

        try:
            subprocess.Popen(
                argv,
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
            )
            return ActionResult(True, f"Launched {label}.")
        except OSError as exc:
            return ActionResult(False, f"Failed to launch {label}: {exc}")

    def close_active_app(self) -> ActionResult:
        hwnd, info = self._get_safe_foreground_window()
        if hwnd is None:
            return ActionResult(False, info)
        ok = bool(self._user32.PostMessageW(hwnd, WM_CLOSE, 0, 0))
        if ok:
            return ActionResult(True, f"Sent graceful close (WM_CLOSE) to '{info}'.")
        return ActionResult(False, f"Could not close '{info}' (may be elevated/admin).")

    # ------------------------------------------------------------------
    # Window controls
    # ------------------------------------------------------------------
    def minimize_window(self) -> ActionResult:
        hwnd, info = self._get_safe_foreground_window()
        if hwnd is None:
            return ActionResult(False, info)
        self._user32.ShowWindow(hwnd, SW_MINIMIZE)
        return ActionResult(True, f"Minimized '{info}'.")

    def maximize_window(self) -> ActionResult:
        hwnd, info = self._get_safe_foreground_window()
        if hwnd is None:
            return ActionResult(False, info)
        self._user32.ShowWindow(hwnd, SW_MAXIMIZE)
        return ActionResult(True, f"Maximized '{info}'.")

    def show_desktop(self) -> ActionResult:
        try:
            self._send_key_combo((VK_LWIN, VK_D))
            return ActionResult(True, "Toggled desktop view (Win+D).")
        except OSError as exc:
            return ActionResult(False, f"Show desktop failed: {exc}")

    def switch_window(self) -> ActionResult:
        try:
            self._send_key_combo((VK_MENU, VK_TAB))
            return ActionResult(True, "Switched window (Alt+Tab).")
        except OSError as exc:
            return ActionResult(False, f"Switch window failed: {exc}")

    # ------------------------------------------------------------------
    # Audio, media, screenshot & fullscreen
    # ------------------------------------------------------------------
    def volume_up(self, steps: int = 2) -> ActionResult:
        count = max(1, min(int(steps), 10))
        try:
            for _ in range(count):
                self._send_key_combo((VK_VOLUME_UP,))
            return ActionResult(True, f"Volume up (+{count} ticks).")
        except OSError as exc:
            return ActionResult(False, f"Volume up failed: {exc}")

    def volume_down(self, steps: int = 2) -> ActionResult:
        count = max(1, min(int(steps), 10))
        try:
            for _ in range(count):
                self._send_key_combo((VK_VOLUME_DOWN,))
            return ActionResult(True, f"Volume down (-{count} ticks).")
        except OSError as exc:
            return ActionResult(False, f"Volume down failed: {exc}")

    def mute_toggle(self) -> ActionResult:
        try:
            self._send_key_combo((VK_VOLUME_MUTE,))
            return ActionResult(True, "Toggled audio mute.")
        except OSError as exc:
            return ActionResult(False, f"Mute toggle failed: {exc}")

    def media_play_pause(self) -> ActionResult:
        try:
            self._send_key_combo((VK_MEDIA_PLAY_PAUSE,))
            return ActionResult(True, "Toggled media play/pause.")
        except OSError as exc:
            return ActionResult(False, f"Media play/pause failed: {exc}")

    def media_next(self) -> ActionResult:
        try:
            self._send_key_combo((VK_MEDIA_NEXT_TRACK,))
            return ActionResult(True, "Skipped to next track.")
        except OSError as exc:
            return ActionResult(False, f"Media next failed: {exc}")

    def media_prev(self) -> ActionResult:
        try:
            self._send_key_combo((VK_MEDIA_PREV_TRACK,))
            return ActionResult(True, "Returned to previous track.")
        except OSError as exc:
            return ActionResult(False, f"Media previous failed: {exc}")

    def screenshot(self) -> ActionResult:
        try:
            self._send_key_combo((VK_LWIN, VK_SHIFT, VK_S))
            return ActionResult(True, "Opened Windows screenshot overlay (Win+Shift+S).")
        except OSError as exc:
            return ActionResult(False, f"Screenshot failed: {exc}")

    def toggle_fullscreen(self) -> ActionResult:
        try:
            self._send_key_combo((VK_F11,))
            return ActionResult(True, "Toggled fullscreen (F11).")
        except OSError as exc:
            return ActionResult(False, f"Toggle fullscreen failed: {exc}")
