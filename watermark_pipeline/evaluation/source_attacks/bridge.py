"""Auditable access to the single shared attack implementation.

Every baseline, the proposal, the normal-attack runner, and the real-life
journey runner import ``watermark_pipeline.shared.attacks``.  This bridge only
adds source hashing and preset validation; it does not load or reimplement a
second attack module.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import ModuleType
from typing import Any

from watermark_pipeline.shared import attacks as _attacks

ROOT = Path(__file__).resolve().parents[3]
ATTACK_SOURCE_RELATIVE_PATH = Path("watermark_pipeline/shared/attacks.py")
ATTACK_SOURCE_PATH = Path(_attacks.__file__).resolve()
_SOURCE_PRESETS = ("none", "lite", "full", "stress", "script", "requested", "grid")


def attack_source_sha256() -> str:
    return hashlib.sha256(ATTACK_SOURCE_PATH.read_bytes()).hexdigest()


def load_source_attack_module() -> ModuleType:
    return _attacks


def available_source_presets() -> tuple[str, ...]:
    return _SOURCE_PRESETS


def source_attack_suite(preset: str = "lite", *, include_none: bool = False) -> tuple[Any, ...]:
    key = str(preset).strip().lower()
    if key not in _SOURCE_PRESETS:
        raise ValueError(f"Unknown source preset {key!r}; choose from {_SOURCE_PRESETS}")
    return tuple(_attacks.default_attack_suite(include_none=include_none, preset=key))


def apply_source_attack(image, config):
    return _attacks.apply_attack(image, config)


__all__ = [
    "ROOT", "ATTACK_SOURCE_RELATIVE_PATH", "ATTACK_SOURCE_PATH",
    "attack_source_sha256", "load_source_attack_module",
    "available_source_presets", "source_attack_suite", "apply_source_attack",
]
