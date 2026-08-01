"""Pilot quality-equated calibration for semantic journey severity.

Semantic severity is converted to a target normalized RMSE.  For each medium
and operation, a public candidate grid is searched and the native severity with
closest observed loss is frozen in a machine-readable map.  A larger paper run
should rebuild the map on a declared development corpus.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from .grammar import JourneyTemplate
from .realizations import _apply_one, _media_key


def normalized_rmse(reference: Any, test: Any, *, media_type: str) -> float:
    key = _media_key(media_type)
    ref = np.asarray(reference).astype(np.float64)
    obs = np.asarray(test).astype(np.float64)
    if ref.shape != obs.shape:
        raise ValueError("quality loss requires equal carrier shapes")
    dynamic_range = 65535.0 if key == "audio" else 255.0
    return float(np.sqrt(np.mean((ref - obs) ** 2)) / dynamic_range)


def semantic_target_loss(severity: float) -> float:
    value = float(severity)
    if not 0.0 <= value <= 1.0:
        raise ValueError("semantic severity must be in [0,1]")
    # 1.0 corresponds to a 5% dynamic-range RMS perturbation.
    return 0.05 * value


def build_pilot_severity_map(
    carriers: dict[str, Any],
    journeys: Iterable[JourneyTemplate],
    *,
    candidates: Iterable[float] = tuple(np.linspace(0.0, 1.0, 11)),
    seed: int = 91021,
) -> dict[str, Any]:
    options = tuple(float(value) for value in candidates)
    if not options or any(not 0.0 <= value <= 1.0 for value in options):
        raise ValueError("native severity candidates must be in [0,1]")
    requested = sorted(
        {
            (operation.operation.value, float(operation.severity))
            for journey in journeys
            for operation in journey.operations
        }
    )
    mapping: dict[str, Any] = {
        "schema_version": 1,
        "quality_loss": "normalized_rmse",
        "semantic_target_law": "target_nrmse = 0.05 * semantic_severity",
        "candidate_native_severities": list(options),
        "media": {},
    }
    for media_type, carrier in carriers.items():
        key = _media_key(media_type)
        media_rows: dict[str, Any] = {}
        for operation_name, semantic_severity in requested:
            target = semantic_target_loss(semantic_severity)
            candidates_rows = []
            from .grammar import SemanticOperation

            operation = SemanticOperation(operation_name)
            for position, native_severity in enumerate(options):
                output, implementation, parameters = _apply_one(
                    carrier,
                    key,
                    operation,
                    native_severity,
                    seed + position * 997 + sum(ord(ch) for ch in key + operation_name),
                )
                loss = normalized_rmse(carrier, output, media_type=key)
                candidates_rows.append(
                    {
                        "native_severity": native_severity,
                        "observed_nrmse": loss,
                        "distance_to_target": abs(loss - target),
                        "implementation_id": implementation,
                        "parameters": parameters,
                    }
                )
            selected = min(
                candidates_rows,
                key=lambda row: (row["distance_to_target"], row["native_severity"]),
            )
            media_rows.setdefault(operation_name, {})[f"{semantic_severity:.6f}"] = {
                "semantic_severity": semantic_severity,
                "target_nrmse": target,
                "native_severity": selected["native_severity"],
                "observed_nrmse": selected["observed_nrmse"],
                "implementation_id": selected["implementation_id"],
                "parameters": selected["parameters"],
            }
        mapping["media"][key] = media_rows
    return mapping


def resolve_native_severity(
    severity_map: dict[str, Any] | None,
    *,
    media_type: str,
    operation: str,
    semantic_severity: float,
) -> tuple[float, dict[str, Any] | None]:
    if severity_map is None:
        return float(semantic_severity), None
    key = _media_key(media_type)
    record = (
        severity_map.get("media", {})
        .get(key, {})
        .get(str(operation), {})
        .get(f"{float(semantic_severity):.6f}")
    )
    if record is None:
        raise KeyError(
            f"severity map has no entry for media={key}, operation={operation}, "
            f"semantic_severity={semantic_severity}"
        )
    return float(record["native_severity"]), dict(record)


__all__ = [
    "normalized_rmse",
    "semantic_target_loss",
    "build_pilot_severity_map",
    "resolve_native_severity",
]
