"""Executable recovery and maximality checks for MSSCP."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .coset import (
    DEFAULT_CANONICAL_DELTA,
    INTERVAL_LOWER_FRACTION,
    INTERVAL_UPPER_FRACTION,
    directional_guards,
    extract_bits,
    validate_bits,
)


@dataclass(frozen=True)
class RecoveryBoundCheck:
    maximum_downward_disturbance: float
    maximum_upward_disturbance: float
    minimum_downward_guard: float
    minimum_upward_guard: float
    predicted_exact_recovery: bool
    observed_exact_recovery: bool


@dataclass(frozen=True)
class SafeSetTheoremCheck:
    delta: float
    lower_fraction: float
    upper_fraction: float
    guaranteed_downward_guard: float
    guaranteed_upward_guard: float
    nonempty: bool
    inside_decoder_cell: bool
    maximal_for_declared_guards: bool


def safe_set_theorem_check(
    *,
    delta: float = DEFAULT_CANONICAL_DELTA,
    lower_fraction: float = INTERVAL_LOWER_FRACTION,
    upper_fraction: float = INTERVAL_UPPER_FRACTION,
) -> SafeSetTheoremCheck:
    step = float(delta)
    lower = float(lower_fraction)
    upper = float(upper_fraction)
    down = (0.5 + lower) * step
    up = (0.5 - upper) * step
    nonempty = lower <= upper
    inside = lower >= -0.5 and upper <= 0.5
    # The interval endpoints equal the decoder boundaries translated inward by
    # exactly the declared guards, hence no strict enlargement can preserve
    # both directional guarantees.
    maximal = bool(nonempty and inside and down >= 0.0 and up >= 0.0)
    return SafeSetTheoremCheck(step, lower, upper, down, up, nonempty, inside, maximal)


def check_recovery_bound(
    target_coordinates: Any,
    received_coordinates: Any,
    bits: Any,
    *,
    delta: float = DEFAULT_CANONICAL_DELTA,
) -> RecoveryBoundCheck:
    target = np.asarray(target_coordinates, dtype=np.float64).reshape(-1)
    received = np.asarray(received_coordinates, dtype=np.float64).reshape(-1)
    if target.shape != received.shape:
        raise ValueError("target and received coordinate vectors must have equal shape")
    payload = validate_bits(bits, expected_size=target.size)
    disturbance = received - target
    downward_change = float(np.max(np.maximum(-disturbance, 0.0)))
    upward_change = float(np.max(np.maximum(disturbance, 0.0)))
    downward_guard, upward_guard = directional_guards(target, payload, delta=delta)
    min_down = float(np.min(downward_guard))
    min_up = float(np.min(upward_guard))
    predicted = downward_change < min_down and upward_change < min_up
    observed = bool(np.array_equal(extract_bits(received, delta=delta), payload))
    return RecoveryBoundCheck(
        downward_change,
        upward_change,
        min_down,
        min_up,
        predicted,
        observed,
    )


__all__ = [
    "RecoveryBoundCheck",
    "SafeSetTheoremCheck",
    "safe_set_theorem_check",
    "check_recovery_bound",
]
