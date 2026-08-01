"""Shared Maximal Safe-Set Coset Projection (MSSCP).

Every carrier adapter maps native media to canonical scalar coordinates. This
module is the *only* payload embedder/decoder used by image, video, audio and
mutable-byte carriers.

The public nearest-integer parity decoder assigns coordinate ``z`` to bit
``round(z / delta) mod 2``.  For a requested bit ``b`` and integer ``k`` with
``k mod 2 = b``, MSSCP defines the decoder-safe set

    S_k = [(k - 1/2) delta + g_down,
           (k + 1/2) delta - g_up].

Equivalently, with normalized interval fractions ``lower`` and ``upper``,

    S_k = [(k + lower) delta, (k + upper) delta],
    lower = -1/2 + g_down/delta,
    upper =  1/2 - g_up/delta.

Embedding is Euclidean projection onto the union of all requested-parity safe
sets.  This set is maximal for the declared directional guard: enlarging it
inside any decoder cell necessarily includes a point less than the requested
guard from a wrong-parity boundary.  Metric projection is pointwise
minimum-distortion among all embeddings satisfying the same guard.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

CORE_OPERATOR_ID = "msscp_maximal_safe_set_v1"
DEFAULT_CANONICAL_DELTA = 14.5
SAFE_SET_HALF_WIDTH = 0.085
INTERVAL_LOWER_FRACTION = -SAFE_SET_HALF_WIDTH
INTERVAL_UPPER_FRACTION = SAFE_SET_HALF_WIDTH


@dataclass(frozen=True)
class SafeSetSpecification:
    """One normalized safe-set specification for the public parity decoder."""

    delta: float = DEFAULT_CANONICAL_DELTA
    lower_fraction: float = INTERVAL_LOWER_FRACTION
    upper_fraction: float = INTERVAL_UPPER_FRACTION

    @property
    def downward_guard(self) -> float:
        return (0.5 + self.lower_fraction) * self.delta

    @property
    def upward_guard(self) -> float:
        return (0.5 - self.upper_fraction) * self.delta

    @property
    def minimum_guard(self) -> float:
        return min(self.downward_guard, self.upward_guard)

    @property
    def interval_width(self) -> float:
        return (self.upper_fraction - self.lower_fraction) * self.delta


DEFAULT_SAFE_SET = SafeSetSpecification()


@dataclass(frozen=True)
class CosetProjection:
    coordinates: np.ndarray
    indices: np.ndarray
    displacement: np.ndarray
    interval_lower: np.ndarray
    interval_upper: np.ndarray


def _validate_delta(delta: float) -> float:
    value = float(delta)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("canonical delta must be a finite positive number")
    return value


def _validate_interval(lower_fraction: float, upper_fraction: float) -> tuple[float, float]:
    lower = float(lower_fraction)
    upper = float(upper_fraction)
    if not np.isfinite(lower) or not np.isfinite(upper):
        raise ValueError("safe-set fractions must be finite")
    if lower < -0.5 or upper > 0.5 or lower > upper:
        raise ValueError("safe set must be a nonempty subset of one decoder cell")
    return lower, upper


def safe_set_from_guards(
    *, delta: float, downward_guard: float, upward_guard: float
) -> SafeSetSpecification:
    """Construct the unique maximal decoder-safe interval for given guards."""
    step = _validate_delta(delta)
    down = float(downward_guard)
    up = float(upward_guard)
    if not np.isfinite(down) or not np.isfinite(up) or down < 0.0 or up < 0.0:
        raise ValueError("directional guards must be finite and nonnegative")
    lower = -0.5 + down / step
    upper = 0.5 - up / step
    _validate_interval(lower, upper)
    return SafeSetSpecification(step, lower, upper)


def validate_bits(bits: Any, *, expected_size: int | None = None) -> np.ndarray:
    array = np.asarray(bits).reshape(-1)
    if expected_size is not None and array.size != int(expected_size):
        raise ValueError(f"expected exactly {expected_size} bits; received {array.size}")
    if array.size == 0 or np.any((array != 0) & (array != 1)):
        raise ValueError("payload bits must be a non-empty binary vector")
    return array.astype(np.uint8, copy=False)


def _broadcast_float_bound(value: Any, shape: tuple[int, ...], *, lower: bool) -> np.ndarray:
    if value is None:
        fill = -np.inf if lower else np.inf
        return np.full(shape, fill, dtype=np.float64)
    array = np.asarray(value, dtype=np.float64)
    if np.any(~np.isfinite(array)):
        raise ValueError("coset bounds must be finite when supplied")
    return np.broadcast_to(array, shape).astype(np.float64, copy=False)


def project_coordinates(
    coordinates: Any,
    bits: Any,
    *,
    delta: float = DEFAULT_CANONICAL_DELTA,
    min_coordinate: Any | None = None,
    max_coordinate: Any | None = None,
    lower_fraction: float = INTERVAL_LOWER_FRACTION,
    upper_fraction: float = INTERVAL_UPPER_FRACTION,
) -> CosetProjection:
    """Project onto the nearest requested-parity maximal safe interval.

    Optional native-validity bounds intersect each candidate interval. Two
    adjacent parity intervals suffice for exact nearest-set projection. Ties
    deterministically select the lower interval.
    """
    step = _validate_delta(delta)
    lower_fraction, upper_fraction = _validate_interval(lower_fraction, upper_fraction)
    values = np.asarray(coordinates, dtype=np.float64).reshape(-1)
    if values.size == 0 or np.any(~np.isfinite(values)):
        raise ValueError("canonical coordinates must be finite and non-empty")
    payload = validate_bits(bits, expected_size=values.size).astype(np.int64)

    lower_bound = _broadcast_float_bound(min_coordinate, values.shape, lower=True)
    upper_bound = _broadcast_float_bound(max_coordinate, values.shape, lower=False)
    if np.any(lower_bound > upper_bound):
        raise ValueError("minimum coordinate exceeds maximum coordinate")

    normalized = values / step
    normalized_min = lower_bound / step
    normalized_max = upper_bound / step

    q_min = np.ceil((normalized_min - payload - upper_fraction) / 2.0)
    q_max = np.floor((normalized_max - payload - lower_fraction) / 2.0)
    q_min = np.where(np.isneginf(q_min), -2**60, q_min).astype(np.int64)
    q_max = np.where(np.isposinf(q_max), 2**60, q_max).astype(np.int64)
    if np.any(q_min > q_max):
        raise ValueError("coordinate bounds contain no requested-parity safe interval")

    q0 = np.floor((normalized - payload - lower_fraction) / 2.0).astype(np.int64)
    q1 = q0 + 1
    q0 = np.minimum(np.maximum(q0, q_min), q_max)
    q1 = np.minimum(np.maximum(q1, q_min), q_max)

    def candidate(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k = payload + 2 * q
        lo = np.maximum(k.astype(np.float64) + lower_fraction, normalized_min)
        hi = np.minimum(k.astype(np.float64) + upper_fraction, normalized_max)
        point = np.minimum(np.maximum(normalized, lo), hi)
        return point, lo, hi

    p0, lo0, hi0 = candidate(q0)
    p1, lo1, hi1 = candidate(q1)
    choose_first = np.abs(p0 - normalized) <= np.abs(p1 - normalized)
    q = np.where(choose_first, q0, q1)
    projected_n = np.where(choose_first, p0, p1)
    interval_lo_n = np.where(choose_first, lo0, lo1)
    interval_hi_n = np.where(choose_first, hi0, hi1)
    indices = payload + 2 * q

    projected = projected_n * step
    return CosetProjection(
        coordinates=projected,
        indices=indices,
        displacement=projected - values,
        interval_lower=interval_lo_n * step,
        interval_upper=interval_hi_n * step,
    )


def extract_bits(coordinates: Any, *, delta: float = DEFAULT_CANONICAL_DELTA) -> np.ndarray:
    step = _validate_delta(delta)
    values = np.asarray(coordinates, dtype=np.float64).reshape(-1)
    if values.size == 0 or np.any(~np.isfinite(values)):
        raise ValueError("canonical coordinates must be finite and non-empty")
    return (np.rint(values / step).astype(np.int64) & 1).astype(np.uint8)


def directional_guards(
    coordinates: Any,
    bits: Any,
    *,
    delta: float = DEFAULT_CANONICAL_DELTA,
) -> tuple[np.ndarray, np.ndarray]:
    """Return coordinate-wise distance to lower/upper wrong-bit boundaries."""
    step = _validate_delta(delta)
    values = np.asarray(coordinates, dtype=np.float64).reshape(-1)
    payload = validate_bits(bits, expected_size=values.size).astype(np.int64)
    normalized = values / step
    indices = np.rint(normalized).astype(np.int64)
    correct = (indices & 1) == payload
    downward = (normalized - (indices.astype(np.float64) - 0.5)) * step
    upward = ((indices.astype(np.float64) + 0.5) - normalized) * step
    return np.where(correct, downward, -downward), np.where(correct, upward, -upward)


def decision_guards(
    coordinates: Any,
    bits: Any,
    *,
    delta: float = DEFAULT_CANONICAL_DELTA,
) -> np.ndarray:
    downward, upward = directional_guards(coordinates, bits, delta=delta)
    return np.minimum(downward, upward)


def core_operator_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


__all__ = [
    "CORE_OPERATOR_ID",
    "DEFAULT_CANONICAL_DELTA",
    "SAFE_SET_HALF_WIDTH",
    "INTERVAL_LOWER_FRACTION",
    "INTERVAL_UPPER_FRACTION",
    "SafeSetSpecification",
    "DEFAULT_SAFE_SET",
    "CosetProjection",
    "safe_set_from_guards",
    "validate_bits",
    "project_coordinates",
    "extract_bits",
    "directional_guards",
    "decision_guards",
    "core_operator_sha256",
]
