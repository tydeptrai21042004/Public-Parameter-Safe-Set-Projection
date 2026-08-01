"""Mutable byte-array adapter using pair-difference canonical coordinates."""
from __future__ import annotations

from typing import Any

import numpy as np

from watermark_pipeline.canonical import (
    AdapterDeclaration,
    DEFAULT_PROFILE,
    CanonicalProfile,
    extract_bits,
    project_coordinates,
)
from watermark_pipeline.payloads import PAYLOAD_BITS

from .base import AdapterEmbedding, CarrierAdapter

BINARY_CARRIER_BYTES = 2 * PAYLOAD_BITS


def _pack(stream: Any) -> np.ndarray:
    if isinstance(stream, (bytes, bytearray, memoryview)):
        array = np.frombuffer(bytes(stream), dtype=np.uint8).copy()
    else:
        array = np.asarray(stream, dtype=np.uint8).reshape(-1).copy()
    if array.size < BINARY_CARRIER_BYTES:
        raise ValueError(f"binary host needs at least {BINARY_CARRIER_BYTES} mutable bytes")
    return array


def _synthesize_pair_difference(pairs: np.ndarray, target_difference: np.ndarray) -> np.ndarray:
    output = pairs.astype(np.int16, copy=True)
    for index, target in enumerate(target_difference.astype(np.int16)):
        d = int(target)
        # A valid byte pair with difference d has a sum in [|d|, 510-|d|]
        # and the same parity as d.  Pick the nearest such sum to the host sum.
        host_sum = int(output[index, 0]) + int(output[index, 1])
        lower, upper = abs(d), 510 - abs(d)
        candidate_sum = min(max(host_sum, lower), upper)
        if (candidate_sum - d) & 1:
            down = candidate_sum - 1
            up = candidate_sum + 1
            valid_down = down >= lower
            valid_up = up <= upper
            if valid_down and valid_up:
                candidate_sum = down if abs(host_sum - down) <= abs(up - host_sum) else up
            elif valid_down:
                candidate_sum = down
            elif valid_up:
                candidate_sum = up
            else:  # pragma: no cover - bounds guarantee one parity-compatible sum
                raise RuntimeError("no valid byte-pair synthesis sum")
        left = (candidate_sum + d) // 2
        right = (candidate_sum - d) // 2
        if not (0 <= left <= 255 and 0 <= right <= 255):
            raise RuntimeError("byte-pair synthesis escaped uint8 bounds")
        output[index] = (left, right)
    return output.astype(np.uint8)


class BinaryDifferenceAdapter(CarrierAdapter):
    declaration = AdapterDeclaration(
        adapter_id="binary_pair_difference_msscp_v25",
        media_type="binary",
        analysis_space="normalized signed differences of disjoint mutable byte pairs",
        synthesis_constraint="nearest valid uint8 pair with parity-compatible preserved sum",
    )

    def __init__(self, *, profile: CanonicalProfile = DEFAULT_PROFILE) -> None:
        self.profile = profile
        self.delta = float(profile.canonical_delta)
        self.scale = float(profile.binary_coordinate_scale)
        if self.delta <= 0.0 or self.scale <= 0.0:
            raise ValueError("binary adapter parameters must be positive")
        self.native_cell = self.delta * self.scale
        if abs(self.native_cell - round(self.native_cell)) > 1e-10:
            raise ValueError("binary native lattice cell must be integral for exact synthesis")

    def analyze(self, media: Any) -> np.ndarray:
        stream = _pack(media)
        pairs = stream[:BINARY_CARRIER_BYTES].reshape(PAYLOAD_BITS, 2).astype(np.int16)
        return (pairs[:, 0] - pairs[:, 1]).astype(np.float64) / self.scale

    def embed(self, media: Any, bits: np.ndarray, *, verify_clean: bool = True) -> AdapterEmbedding:
        original = _pack(media)
        source = self.analyze(original)
        # The frozen normalization maps the shared step to an 8-level native byte difference.
        maximum_index = int(np.floor(255.0 / self.native_cell))
        projection = project_coordinates(
            source,
            bits,
            delta=self.delta,
            min_coordinate=-maximum_index * self.delta,
            max_coordinate=maximum_index * self.delta,
        )
        target_difference = np.rint(projection.coordinates * self.scale).astype(np.int16)
        marked = original.copy()
        pairs = original[:BINARY_CARRIER_BYTES].reshape(PAYLOAD_BITS, 2)
        marked[:BINARY_CARRIER_BYTES] = _synthesize_pair_difference(pairs, target_difference).reshape(-1)
        observed = self.analyze(marked)
        recovered = extract_bits(observed, delta=self.delta)
        clean_ber = float(np.mean(recovered != bits))
        if verify_clean and clean_ber != 0.0:
            raise RuntimeError("binary canonical clean verification failed")
        difference = original[:BINARY_CARRIER_BYTES].astype(np.float64) - marked[:BINARY_CARRIER_BYTES].astype(np.float64)
        return AdapterEmbedding(
            marked_media=marked,
            target_coordinates=projection.coordinates,
            observed_coordinates=observed,
            metadata={
                "mapping": self.declaration.analysis_space,
                "adapter_id": self.declaration.adapter_id,
                "coordinate_scale": self.scale,
                "native_cell": self.native_cell,
                "canonical_delta": self.delta,
                "carrier_bytes": BINARY_CARRIER_BYTES,
                "payload_repeated": False,
                "error_correction": False,
                "robustness_scope": "mutable byte arrays under bounded byte-edit channels",
                "profile": self.profile.to_dict(),
            },
            diagnostics={"target_displacement_linf": float(np.max(np.abs(projection.displacement)))},
            quality={
                "clean_ber": clean_ber,
                "changed_byte_fraction": float(np.mean(difference != 0.0)),
                "byte_rmse": float(np.sqrt(np.mean(difference * difference))),
            },
        )


__all__ = ["BINARY_CARRIER_BYTES", "BinaryDifferenceAdapter"]
