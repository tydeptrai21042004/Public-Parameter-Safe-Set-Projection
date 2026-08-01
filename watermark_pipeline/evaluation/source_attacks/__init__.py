"""Auditable bridge to the single merged normal-attack implementation."""
from .bridge import (
    ATTACK_SOURCE_PATH, ATTACK_SOURCE_RELATIVE_PATH, apply_source_attack,
    attack_source_sha256, available_source_presets, load_source_attack_module,
    source_attack_suite,
)

__all__ = [
    "ATTACK_SOURCE_PATH", "ATTACK_SOURCE_RELATIVE_PATH", "apply_source_attack",
    "attack_source_sha256", "available_source_presets",
    "load_source_attack_module", "source_attack_suite",
]
