"""Unit tests for YAML configuration loading and schema validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from gesture_system.actions import create_default_registry
from gesture_system.config_loader import ConfigError, load_config

ROOT_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


def test_default_config_loads_cleanly() -> None:
    reg = create_default_registry()
    cfg = load_config(ROOT_CONFIG, reg)
    assert cfg.safety.dry_run is True
    assert "fist" in cfg.bindings
    assert "spiderman" in cfg.bindings
    assert len(cfg.gestures) >= 15


def test_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "does_not_exist.yaml", create_default_registry())


def test_unknown_action_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        """
gestures:
  fist:
    fingers: {thumb: curled, index: curled, middle: curled, ring: curled, pinky: curled}
  thumbs_up:
    fingers: {thumb: extended, index: curled, middle: curled, ring: curled, pinky: curled}
  open_palm:
    fingers: {thumb: extended, index: extended, middle: extended, ring: extended, pinky: extended}
  ok_sign:
    fingers: {thumb: any, index: any, middle: extended, ring: extended, pinky: extended}
bindings:
  fist:
    action: format_hard_drive
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="unknown action"):
        load_config(bad, create_default_registry())


def test_invalid_finger_state_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad_finger.yaml"
    bad.write_text(
        """
gestures:
  weird:
    fingers: {thumb: sideways}
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="must be one of"):
        load_config(bad, create_default_registry())
