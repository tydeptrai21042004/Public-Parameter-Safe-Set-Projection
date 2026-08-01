"""Metrics establishing whether composed journeys add information."""
from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy.stats import kendalltau


def journey_interaction(full_ber: float, isolated_stage_bers: Iterable[float]) -> float:
    stages = np.asarray(list(isolated_stage_bers), dtype=np.float64)
    if stages.size == 0 or np.any(~np.isfinite(stages)):
        raise ValueError("isolated stage BER values must be finite and non-empty")
    return float(full_ber - np.max(stages))


def rank_stability(isolated_scores: Iterable[float], journey_scores: Iterable[float]) -> dict[str, float]:
    isolated = np.asarray(list(isolated_scores), dtype=np.float64)
    journey = np.asarray(list(journey_scores), dtype=np.float64)
    if isolated.shape != journey.shape or isolated.size < 2:
        raise ValueError("score vectors must have equal shape and contain at least two methods")
    statistic, pvalue = kendalltau(isolated, journey, nan_policy="raise")
    return {"kendall_tau": float(statistic), "pvalue": float(pvalue)}


__all__ = ["journey_interaction", "rank_stability"]
