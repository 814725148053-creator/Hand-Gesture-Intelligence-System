"""Action registry and OS backend exports."""

from .base import NoOpFallbackBackend, OSActionBackend
from .registry import ActionRegistry, ActionSpec, create_default_backend, create_default_registry

__all__ = [
    "ActionRegistry",
    "ActionSpec",
    "NoOpFallbackBackend",
    "OSActionBackend",
    "create_default_backend",
    "create_default_registry",
]
