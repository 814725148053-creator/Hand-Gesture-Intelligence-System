"""CLI entry point for the Hand Gesture Intelligence System."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from gesture_system.actions import create_default_registry
from gesture_system.config_loader import ConfigError, load_config
from gesture_system.tracker import ModelNotFoundError

DEFAULT_CONFIG = Path(__file__).parent / "config.yaml"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hand Gesture Intelligence System for Desktop Control",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Path to YAML config file (default: {DEFAULT_CONFIG.name}).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Force dry-run mode (log actions instead of executing OS commands).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Enable live OS command execution (overrides safety.dry_run: true).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Override camera device index from config.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the OpenCV preview window.",
    )
    parser.add_argument(
        "--list-actions",
        action="store_true",
        help="List all registered desktop action IDs and exit.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate configuration file and exit without opening the camera.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity (default: INFO).",
    )
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    registry = create_default_registry()

    if args.list_actions:
        print(f"{'ACTION ID':<22} {'RISK':<10} {'CONFIRM':<9} DESCRIPTION")
        print("-" * 82)
        for spec in registry.list_specs():
            confirm = "YES" if spec.default_requires_confirmation else "no"
            print(f"{spec.action_id:<22} {spec.risk_level.value:<10} {confirm:<9} {spec.description}")
        return 0

    try:
        config = load_config(args.config, registry)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.camera is not None:
        from dataclasses import replace

        config = replace(config, camera=replace(config.camera, index=args.camera))

    if args.validate:
        print(
            f"Config OK: {len(config.gestures)} gestures, "
            f"{len(config.bindings)} bindings, dry_run={config.safety.dry_run}."
        )
        return 0

    dry_run_override = None
    if args.dry_run:
        dry_run_override = True
    elif args.live:
        dry_run_override = False

    try:
        from gesture_system.app import GestureControlApp

        app = GestureControlApp(
            config=config,
            registry=registry,
            dry_run_override=dry_run_override,
            headless=args.headless,
        )
        return app.run()
    except ModelNotFoundError as exc:
        print(f"\nMissing model file:\n{exc}", file=sys.stderr)
        return 3
    except RuntimeError as exc:
        print(f"\nStartup error: {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
