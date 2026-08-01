"""Generic quality-equated severity calibration utilities."""
from __future__ import annotations

from typing import Any, Callable, Iterable

import numpy as np


def calibrate_parameter(
    dataset: Iterable[Any],
    candidates: Iterable[Any],
    *,
    transform: Callable[[Any, Any], Any],
    quality_loss: Callable[[Any, Any], float],
    target_loss: float,
) -> dict[str, Any]:
    items = list(dataset)
    options = list(candidates)
    if not items or not options:
        raise ValueError("calibration requires non-empty data and candidate parameters")
    rows = []
    for candidate in options:
        losses = [float(quality_loss(item, transform(item, candidate))) for item in items]
        median = float(np.median(losses))
        rows.append((abs(median - float(target_loss)), candidate, median, losses))
    rows.sort(key=lambda row: row[0])
    _distance, candidate, median, losses = rows[0]
    return {
        "parameter": candidate,
        "median_loss": median,
        "target_loss": float(target_loss),
        "per_item_losses": losses,
    }


__all__ = ["calibrate_parameter"]
