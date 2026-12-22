# Hand Gesture Intelligence System (Desktop Control)

A local, real-time computer-vision system that tracks human hand landmarks from a webcam and maps deliberate gestures to Windows desktop controls—power actions (shut down, restart, sleep, lock), launching/closing applications, media/volume controls, and window management—with strict safety guardrails and zero cloud dependencies.

---

## Target Operating System & Stack

| Component | Choice | Why |
|---|---|---|
| **Primary OS** | **Windows 10 / 11 (64-bit)** | Largest desktop base; provides native Win32 APIs (`LockWorkStation`, `SetSuspendState`, `SendInput`, `WM_CLOSE`, `shutdown.exe`) without brittle third-party automation packages. Non-Windows hosts fall back cleanly to `NoOpFallbackBackend` behind the `OSActionBackend` interface so Linux/macOS adapters can be added later. |
| **Runtime** | Python 3.10 – 3.12 | Mature CV ecosystem and clean typing/dataclasses. |
| **Hand Tracking** | MediaPipe `HandLandmarker` (Tasks API, with legacy `mp.solutions.hands` fallback) | 21 3D hand keypoints, robust to lighting and skin tone variations, real-time on CPU. |
| **Vision & HUD** | OpenCV (`opencv-python`) + NumPy | Webcam capture with DirectShow backend on Windows, LAB lighting normalization (adaptive gamma + CLAHE), and low-overhead overlay HUD. |
| **Configuration** | PyYAML (`config.yaml`) | Human-editable, commented declarative rules for gestures, bindings, and safety timings. |

---

## Architecture

```
Webcam -> ResilientCamera (flip + LAB gamma/CLAHE + reconnect backoff)
       -> HandTracker (MediaPipe 21-landmark + bbox gate + EMA smoother)
       -> GestureClassifier (aspect/scale/rotation-normalized features + YAML rules)
       -> SafetyController (majority vote -> hold timer -> latch/cooldown -> 2-step confirm)
       -> ActionRegistry (dry-run guard + allowlist + risk metadata)
       -> WindowsActionBackend (ctypes Win32 / SendInput / shell=False subprocess)
```

### Project Layout

```
gesture_control/
├── main.py                      # CLI entry point (--dry-run, --live, --validate, --list-actions)
├── config.yaml                  # User-editable gestures, bindings, camera & safety settings
├── download_model.py            # Downloads & verifies models/hand_landmarker.task
├── requirements.txt
├── gesture_system/
│   ├── models.py                # Shared immutable dataclasses and enums
│   ├── config_loader.py         # YAML loader + strict schema validation
│   ├── camera.py                # Resilient webcam capture + lighting normalizer
│   ├── tracker.py               # MediaPipe HandLandmarker wrapper + EMA smoother
│   ├── classifier.py            # Scale/rotation-invariant geometry + rule engine
│   ├── safety.py                # Reliability & confirmation state machine
│   ├── hud.py                   # Real-time OpenCV overlay and confirmation banner
│   ├── app.py                   # Main controller loop and keyboard controls
│   └── actions/
│       ├── base.py              # OSActionBackend interface & NoOpFallbackBackend
│       ├── windows_backend.py   # Native Windows 10/11 actions
│       └── registry.py          # Declarative action catalog & safe dispatcher
└── tests/
    ├── test_classifier.py       # Synthetic 21-landmark gesture & invariance tests
    ├── test_config_loader.py    # Schema validation tests
    ├── test_safety.py           # State machine safety tests
    └── test_actions.py          # Registry dry-run & dispatch tests
```

---

## Default Gesture Set

All gestures are mutually exclusive in finger extension pattern or direction/distance constraints:

| Gesture | Hand Pose | Default Action | Safety |
|---|---|---|---|
| `ok_sign` | Thumb + index touching, 3 fingers up | **Pause / Resume system** | Hold 1.3s |
| `open_palm` | All 5 fingers extended | **Cancel pending / Neutral** | Immediate |
| `pointing_up` | Index only, pointing up | **Volume Up** (repeatable) | Hold 0.4s |
| `pointing_down` | Index only, pointing down | **Volume Down** (repeatable) | Hold 0.4s |
| `thumbs_up` | Thumb only, pointing up | **Confirm pending** (when ARMED) / **Play-Pause** | Hold 0.7s |
| `thumbs_down` | Thumb only, pointing down | **Mute / Unmute** | Hold 0.7s |
| `three_fingers` | Index + middle + ring up | **Switch Window (`Alt+Tab`)** | Hold 0.7s |
| `four_fingers` | Four fingers up, thumb tucked | **Show Desktop (`Win+D`)** | Hold 0.8s |
| `peace` | Index + middle spread (`V`) | **Launch Notepad** (editable) | Hold 0.9s |
| `rock_on` | Index + pinky up | **Launch Calculator** (editable) | Hold 0.9s |
| `fist` | All 5 fingers curled | **Close Active App (`WM_CLOSE`)** | **CONFIRM required** |
| `call_me` | Thumb + pinky up (shaka) | **Lock Screen** | **CONFIRM required** |
| `pinky_up` | Only pinky up | **Sleep PC** | **CONFIRM required** |
| `l_shape` | Thumb + index (`L`) | **Restart PC** (10s grace) | **CONFIRM required** |
| `spiderman` | Thumb + index + pinky up | **Shut Down PC** (10s grace) | **CONFIRM required** |

---

## Setup & Run Instructions

1. **Install Python 3.10–3.12** (64-bit) from https://www.python.org/downloads/ (check *"Add Python to PATH"*).
2. **Create a virtual environment & install dependencies:**
   ```powershell
   cd C:\Users\shali\.gemini\antigravity\scratch\gesture_control
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. **Download the MediaPipe hand landmark model (~7.5 MB):**
   ```powershell
   python download_model.py
   ```
4. **Validate config & inspect available actions:**
   ```powershell
   python main.py --validate
   python main.py --list-actions
   ```
5. **Run unit tests (no webcam required):**
   ```powershell
   pytest -v
   ```
6. **Run in safe Dry-Run mode (default):**
   ```powershell
   python main.py
   ```
   Test gestures, hold timers, and confirmation banners safely—actions are logged instead of executed.
7. **Enable live OS control when satisfied:**
   ```powershell
   python main.py --live
   ```
   *(Or set `safety.dry_run: false` in `config.yaml`.)*

### Runtime Controls (HUD Window)
- `P` or `Space` — Pause / resume gesture recognition (also clears any pending confirmation)
- `Y` / `Enter` — Confirm an armed destructive action
- `N` / `Esc` — Cancel an armed destructive action
- `Q` — Quit cleanly

Optional CLI flags: `--camera 1`, `--dry-run`, `--live`, `--headless`, `--config path\to\file.yaml`, `--log-level DEBUG`.

---

## How to Add a New Gesture or Action

### Add a New Gesture (No Code Needed)
Add a rule under `gestures:` in `config.yaml` and bind it under `bindings:`:
```yaml
gestures:
  index_pinky_thumb_up:
    priority: 72               # Higher runs first to prevent shadowing generic rules
    description: "Custom gesture example"
    fingers:
      thumb: extended          # extended | curled | any
      index: extended
      middle: curled
      ring: curled
      pinky: extended
    # Optional constraints:
    # thumb_direction: up      # up | down | left | right | any
    # max_distances: { thumb_index: 0.40 }
    # min_distances: { index_middle: 0.45 }

bindings:
  index_pinky_thumb_up:
    action: screenshot
    hold_seconds: 0.8
    cooldown_seconds: 1.5
```
Verify with `python main.py --validate`.

### Add a New OS Action
1. Add an abstract method to `OSActionBackend` and `NoOpFallbackBackend` in `gesture_system/actions/base.py`.
2. Implement it in `WindowsActionBackend` (`gesture_system/actions/windows_backend.py`) using `ctypes` / `SendInput` / `subprocess` (`shell=False`).
3. Register an `ActionSpec` (with `action_id`, `risk_level`, `default_requires_confirmation`, and `handler`) in `create_default_registry()` (`gesture_system/actions/registry.py`).
4. Bind any gesture to the new `action_id` in `config.yaml`.

---

## Key Design Decisions

### 1. Gesture Classification
- **Isotropic, scale-invariant coordinates:** `x` is scaled by `width / height` to undo widescreen distortion; distances are divided by `palm_size = dist(wrist, middle_mcp)` so accuracy is unaffected by distance from the webcam.
- **Rotation-tolerant finger state:** Non-thumb fingers combine **both** wrist-distance ratio (`dist(tip, wrist) / dist(pip, wrist)`) **and** PIP flexion angle (`MCP -> PIP -> TIP`), avoiding brittle `tip.y < pip.y` checks.
- **Anatomically aware thumb:** Combines IP joint angle with normalized distances to both pinky MCP and index MCP, working consistently for both left and right hands.
- **Priority-ordered declarative rules:** More specific poses (e.g., `ok_sign`) are checked before broader ones (`four_fingers`, `open_palm`), preventing accidental shadowing.

### 2. Reducing False Positives & Ensuring Safety
- **Lighting tolerance:** Adaptive gamma + CLAHE operate strictly on the LAB luminance (`L`) channel, stabilizing contrast under dim/backlit scenes without corrupting skin-tone chrominance.
- **Distance & jitter filtering:** Hands smaller than `min_hand_size` (14% of frame height) are ignored; remaining 21 landmarks are smoothed via EMA (`smoothing_alpha`).
- **Temporal stability & hold:** A rolling majority-vote window (`stability_frames` / `stability_window` / `stability_ratio`) must agree before a gesture's hold timer even begins.
- **Latching & cooldowns:** Discrete actions latch after firing and require `release_frames` of a different/unknown pose before re-arming; global and per-gesture cooldowns prevent rapid bursts.
- **Two-step confirmation for destructive actions:** Holding a power or close gesture only transitions to `ARMED`. The user must (a) release the arming gesture, (b) wait past a grace delay (`confirm_delay_seconds`), and (c) deliberately hold `thumbs_up` (or press `Y`) before timeout (`confirm_timeout_seconds`). After confirming, `thumbs_up` is immediately latched so it cannot double-fire `media_play_pause`.
- **Safe defaults & graceful close:** `dry_run: true` ships enabled by default; `shutdown_pc`/`restart_pc` include a 10-second OS grace period (`shutdown /a` cancels); `close_active_app` sends `WM_CLOSE` (respects "Save changes?" prompts) and refuses to target the Gesture Control window or Windows shell classes.

### 3. Safe Failure Modes
- **Camera unavailable / unplugged mid-run:** `ResilientCamera` retries with exponential backoff (0.5s → 5.0s cap), clears landmark smoothing, immediately **cancels any pending `ARMED` confirmation**, and shows a clear status screen without crashing. (If the app was `PAUSED`, it remains `PAUSED` after reconnect.)
- **Unrecognized or ambiguous gesture:** Always maps to `UNKNOWN`, never triggers an action, and breaks hold progress.
- **Invalid config or unknown action:** Rejected strictly on startup with actionable error messages.
- **Missing model file:** Fails cleanly on startup with exact download instructions (`python download_model.py`).
- **Subprocess safety:** `launch_app` uses `shell=False` and validates executable existence first to prevent command injection from config values.

---

## Platform Limitations & Planning Notes

1. **Windows Camera Permissions:** Windows Privacy settings (*Settings → Privacy & security → Camera → Let desktop apps access your camera*) must be enabled; otherwise OpenCV fails to open the device and enters safe reconnect mode.
2. **UIPI / Elevated (Admin) Windows:** Because of Windows User Interface Privilege Isolation, a non-elevated Gesture Control process cannot send `SendInput` hotkeys or `WM_CLOSE` to windows running as Administrator (e.g., Task Manager, elevated terminals). Run Gesture Control at the same privilege level only if you specifically need that—keeping it non-elevated is safer.
3. **Sleep & Modern Standby:** `SetSuspendState(0, 0, 0)` requests standard sleep, but on laptops with **Hibernation** or **Modern Standby (S0 Low Power Idle)** enabled, Windows power policy determines whether the machine sleeps, hibernates, or declines the request.
4. **Secure Desktop / Lock Screen:** Once locked (`LockWorkStation`), Windows suspends normal desktop input and camera visibility to user apps—you cannot unlock the PC via hand gestures.
5. **Webcam Exclusivity:** On Windows, only one application can hold a DirectShow webcam stream at a time. Video-call apps (Zoom, Teams) running simultaneously will cause `ResilientCamera` to report the camera unavailable.
6. **Non-Windows Platforms:** The CV pipeline, classifier, safety engine, and tests are cross-platform, while live OS actions currently implement Windows 10/11 only (`NoOpFallbackBackend` prevents crashes on Linux/macOS).
