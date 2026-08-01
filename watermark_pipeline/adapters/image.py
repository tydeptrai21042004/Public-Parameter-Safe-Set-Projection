"""Image adapter for the shared MSSCP parity-coset operator."""
from __future__ import annotations

from typing import Any

import numpy as np

from watermark_pipeline.proposal.msscp_lpfc import (
    _extract_magnitudes,
    _validate_host,
    embed_msscp_lpfc,
)
from watermark_pipeline.canonical import (
    AdapterDeclaration,
    DEFAULT_PROFILE,
    CanonicalProfile,
    extract_bits,
    project_coordinates,
)

from watermark_pipeline.shared.metrics import psnr

from .base import AdapterEmbedding, CarrierAdapter



class ImageLPFCAdapter(CarrierAdapter):
    declaration = AdapterDeclaration(
        adapter_id="image_msscp_v25",
        media_type="image",
        analysis_space="normalized full-color log-polar Fourier magnitudes",
        synthesis_constraint="deterministic minimum-spread uint8 RGB synthesis",
    )

    def __init__(self, *, profile: CanonicalProfile = DEFAULT_PROFILE) -> None:
        self.profile = profile
        self.delta = float(profile.canonical_delta)
        self.scale = float(profile.image_coordinate_scale)
        if self.delta <= 0.0 or self.scale <= 0.0:
            raise ValueError("canonical delta and image coordinate scale must be positive")

    @property
    def raw_step(self) -> float:
        return self.delta * self.scale

    def analyze(self, media: Any) -> np.ndarray:
        image = _validate_host(np.asarray(media))
        return _extract_magnitudes(image) / self.scale

    def embed(self, media: Any, bits: np.ndarray, *, verify_clean: bool = True) -> AdapterEmbedding:
        host = _validate_host(np.asarray(media))
        source_coordinates = self.analyze(host)
        projection = project_coordinates(
            source_coordinates,
            bits,
            delta=self.delta,
            min_coordinate=0.0,
        )
        marked, diagnostics = embed_msscp_lpfc(
            host,
            bits,
            step=self.raw_step,
            verify_clean=verify_clean,
        )
        observed = self.analyze(marked)
        if verify_clean and not np.array_equal(extract_bits(observed, delta=self.delta), bits):
            raise RuntimeError("image adapter clean verification failed")
        return AdapterEmbedding(
            marked_media=marked,
            target_coordinates=projection.coordinates,
            observed_coordinates=observed,
            metadata={
                "mapping": self.declaration.analysis_space,
                "adapter_id": self.declaration.adapter_id,
                "coordinate_scale": self.scale,
                "canonical_delta": self.delta,
                "raw_step": self.raw_step,
                "payload_repeated": False,
                "error_correction": False,
                "profile": self.profile.to_dict(),
            },
            diagnostics=diagnostics,
            quality={"psnr_db": psnr(host, marked)},
        )


__all__ = ["ImageLPFCAdapter"]
