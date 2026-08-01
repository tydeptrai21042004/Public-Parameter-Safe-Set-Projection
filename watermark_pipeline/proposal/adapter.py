"""Deployment adapter for the single frozen MSSCP proposal."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from watermark_pipeline.canonical import INTERVAL_LOWER_FRACTION, INTERVAL_UPPER_FRACTION
from .msscp_lpfc import DEFAULT_STEP, METHOD_NAME, embed_msscp_lpfc, extract_msscp_lpfc


@dataclass(frozen=True)
class ProposalKey:
    """Public fixed-profile declaration; extraction remains blind."""

    step: float = DEFAULT_STEP
    lower_fraction: float = INTERVAL_LOWER_FRACTION
    upper_fraction: float = INTERVAL_UPPER_FRACTION
    profile_id: str = "msscp_v25_one_step"


class MaximalSafeSetProposal:
    method_id = "proposal_msscp"
    name = METHOD_NAME
    is_blind = True
    requires_side_information = False

    def __init__(self, *, verify_clean: bool = True):
        self.step = float(DEFAULT_STEP)
        self.verify_clean = bool(verify_clean)

    @staticmethod
    def _watermark_to_bits(watermark: np.ndarray) -> np.ndarray:
        array = np.asarray(watermark)
        if array.size != 4096:
            raise ValueError(f"MSSCP requires exactly 4096 bits; received {array.shape}")
        threshold = 0.0 if float(np.max(array)) <= 1.0 else 127.0
        return (array.astype(np.float64).reshape(-1) > threshold).astype(np.uint8)

    @staticmethod
    def _bits_to_watermark(bits: np.ndarray) -> np.ndarray:
        return (np.asarray(bits, dtype=np.uint8).reshape(64, 64) * 255).astype(np.uint8)

    def embed(self, host_rgb: np.ndarray, watermark: np.ndarray):
        bits = self._watermark_to_bits(watermark)
        marked, _ = embed_msscp_lpfc(
            host_rgb, bits, step=self.step, verify_clean=self.verify_clean
        )
        return marked, ProposalKey()

    def extract(
        self,
        marked_rgb: np.ndarray,
        key: ProposalKey | None = None,
        *,
        host_rgb: np.ndarray | None = None,
    ) -> np.ndarray:
        del host_rgb
        if key is not None:
            if abs(float(key.step) - self.step) > 1e-12:
                raise ValueError("MSSCP uses one frozen proposal period; mismatched keys are rejected")
            if abs(float(key.lower_fraction) - INTERVAL_LOWER_FRACTION) > 1e-12 or abs(float(key.upper_fraction) - INTERVAL_UPPER_FRACTION) > 1e-12:
                raise ValueError("MSSCP uses one frozen maximal safe set; mismatched keys are rejected")
        return self._bits_to_watermark(extract_msscp_lpfc(marked_rgb, step=self.step))


__all__ = ["MaximalSafeSetProposal", "ProposalKey"]
