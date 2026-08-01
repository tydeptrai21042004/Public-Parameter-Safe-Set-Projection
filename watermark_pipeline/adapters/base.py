"""Shared adapter result types."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from watermark_pipeline.canonical.conformance import AdapterDeclaration


@dataclass
class AdapterEmbedding:
    marked_media: Any
    target_coordinates: np.ndarray
    observed_coordinates: np.ndarray
    metadata: dict[str, Any]
    diagnostics: Any
    quality: dict[str, float]


class CarrierAdapter:
    declaration: AdapterDeclaration

    def analyze(self, media: Any) -> np.ndarray:  # pragma: no cover - protocol
        raise NotImplementedError

    def embed(self, media: Any, bits: np.ndarray, *, verify_clean: bool = True) -> AdapterEmbedding:  # pragma: no cover
        raise NotImplementedError


__all__ = ["AdapterEmbedding", "CarrierAdapter"]
