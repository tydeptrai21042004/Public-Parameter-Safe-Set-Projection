"""Four-frame spatiotemporal adapter using the shared MSSCP operator."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.fft import dct, idct

from watermark_pipeline.proposal.msscp_lpfc import (
    LOG_RADIAL_CELLS,
    ANGULAR_CELLS,
    _analyze,
    _carrier_indices_for_count,
    _integer_synthesis,
    _validate_host,
)
from watermark_pipeline.canonical import (
    AdapterDeclaration,
    DEFAULT_PROFILE,
    CanonicalProfile,
    extract_bits,
    project_coordinates,
)
from watermark_pipeline.payloads import PAYLOAD_BITS

from watermark_pipeline.shared.metrics import psnr

from .base import AdapterEmbedding, CarrierAdapter

VIDEO_CARRIER_FRAMES = 4
VIDEO_TEMPORAL_COMPONENTS = (1, 2)
VIDEO_BITS_PER_COMPONENT = PAYLOAD_BITS // len(VIDEO_TEMPORAL_COMPONENTS)


def _validate_video(video: Any) -> np.ndarray:
    frames = np.asarray(video)
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("video host must be [frames, H, W, 3]")
    if frames.shape[0] < VIDEO_CARRIER_FRAMES or min(frames.shape[1:3]) < 512:
        raise ValueError("video requires at least four 512x512 RGB frames")
    return np.clip(np.rint(frames), 0, 255).astype(np.uint8)


def _carrier_frame_indices(frame_count: int) -> tuple[int, ...]:
    start = max(0, frame_count // 2 - VIDEO_CARRIER_FRAMES // 2)
    start = min(start, frame_count - VIDEO_CARRIER_FRAMES)
    return tuple(range(start, start + VIDEO_CARRIER_FRAMES))



class VideoSpatiotemporalAdapter(CarrierAdapter):
    declaration = AdapterDeclaration(
        adapter_id="video_spatiotemporal_msscp_v25",
        media_type="video",
        analysis_space="temporal-DCT components of achromatic log-polar maps followed by spatial rFFT magnitudes",
        synthesis_constraint="inverse temporal transform plus deterministic per-frame uint8 RGB synthesis",
    )

    def __init__(self, *, profile: CanonicalProfile = DEFAULT_PROFILE) -> None:
        self.profile = profile
        self.delta = float(profile.canonical_delta)
        self.scale = float(profile.video_coordinate_scale)
        if self.delta <= 0.0 or self.scale <= 0.0:
            raise ValueError("video adapter parameters must be positive")

    def _temporal_maps(self, video: Any) -> tuple[np.ndarray, tuple[int, ...], np.ndarray]:
        frames = _validate_video(video)
        indices = _carrier_frame_indices(frames.shape[0])
        achromatic = np.stack([_analyze(frames[index])[0] for index in indices], axis=0)
        temporal = dct(achromatic, type=2, axis=0, norm="ortho")
        return frames, indices, temporal

    def analyze(self, media: Any) -> np.ndarray:
        _frames, _indices, temporal = self._temporal_maps(media)
        chunks: list[np.ndarray] = []
        carrier = _carrier_indices_for_count(VIDEO_BITS_PER_COMPONENT)
        for component in VIDEO_TEMPORAL_COMPONENTS:
            spectrum = np.fft.rfft2(temporal[component], norm="ortho")
            chunks.append(np.abs(spectrum[carrier[:, 0], carrier[:, 1]]) / self.scale)
        return np.concatenate(chunks)

    def embed(self, media: Any, bits: np.ndarray, *, verify_clean: bool = True) -> AdapterEmbedding:
        frames, indices, temporal = self._temporal_maps(media)
        projected_temporal = temporal.copy()
        chunks = np.array_split(np.asarray(bits, dtype=np.uint8), len(VIDEO_TEMPORAL_COMPONENTS))
        carrier = _carrier_indices_for_count(VIDEO_BITS_PER_COMPONENT)
        target_chunks: list[np.ndarray] = []
        projected_energy = 0.0

        for component, chunk in zip(VIDEO_TEMPORAL_COMPONENTS, chunks, strict=True):
            spectrum = np.fft.rfft2(temporal[component], norm="ortho")
            values = spectrum[carrier[:, 0], carrier[:, 1]]
            magnitude = np.abs(values)
            phase = np.divide(values, magnitude, out=np.ones_like(values), where=magnitude > 1e-12)
            projection = project_coordinates(
                magnitude / self.scale,
                chunk,
                delta=self.delta,
                min_coordinate=0.0,
            )
            projected = spectrum.copy()
            projected[carrier[:, 0], carrier[:, 1]] = phase * (projection.coordinates * self.scale)
            projected_energy += float(np.sum(np.abs(projected - spectrum) ** 2))
            projected_temporal[component] = np.fft.irfft2(
                projected,
                s=(LOG_RADIAL_CELLS, ANGULAR_CELLS),
                norm="ortho",
            )
            target_chunks.append(projection.coordinates)

        projected_frames_maps = idct(projected_temporal, type=2, axis=0, norm="ortho")
        original_frames_maps = idct(temporal, type=2, axis=0, norm="ortho")
        marked = frames.copy()
        clipped_channels = 0
        frame_psnr: list[float] = []
        for local_index, frame_index in enumerate(indices):
            map_deltas = np.zeros((3, LOG_RADIAL_CELLS, ANGULAR_CELLS), dtype=np.float64)
            map_deltas[0] = projected_frames_maps[local_index] - original_frames_maps[local_index]
            marked_frame, clipped = _integer_synthesis(frames[frame_index], map_deltas)
            marked[frame_index] = marked_frame
            clipped_channels += int(clipped)
            frame_psnr.append(psnr(frames[frame_index], marked_frame))

        observed = self.analyze(marked)
        recovered = extract_bits(observed, delta=self.delta)
        clean_ber = float(np.mean(recovered != bits))
        if verify_clean and clean_ber != 0.0:
            raise RuntimeError(
                f"video spatiotemporal clean verification failed with BER={clean_ber:.6f}; "
                "increase the fixed video coordinate scale only in a new declared profile"
            )
        return AdapterEmbedding(
            marked_media=marked,
            target_coordinates=np.concatenate(target_chunks),
            observed_coordinates=observed,
            metadata={
                "mapping": self.declaration.analysis_space,
                "adapter_id": self.declaration.adapter_id,
                "coordinate_scale": self.scale,
                "canonical_delta": self.delta,
                "carrier_frame_indices": list(indices),
                "temporal_components": list(VIDEO_TEMPORAL_COMPONENTS),
                "bits_per_temporal_component": [int(chunk.size) for chunk in chunks],
                "payload_repeated": False,
                "error_correction": False,
                "profile": self.profile.to_dict(),
            },
            diagnostics={
                "projected_spectral_energy": projected_energy,
                "synthesis_clipped_cell_channels": clipped_channels,
            },
            quality={
                "clean_ber": clean_ber,
                "carrier_frame_psnr_db_mean": float(np.mean(frame_psnr)),
                "carrier_frame_psnr_db_min": float(np.min(frame_psnr)),
                "changed_frame_fraction": float(VIDEO_CARRIER_FRAMES / frames.shape[0]),
            },
        )


__all__ = [
    "VIDEO_CARRIER_FRAMES",
    "VIDEO_TEMPORAL_COMPONENTS",
    "VIDEO_BITS_PER_COMPONENT",
    "VideoSpatiotemporalAdapter",
]
