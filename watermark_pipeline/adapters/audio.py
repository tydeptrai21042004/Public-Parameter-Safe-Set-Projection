"""Gain-invariant PCM16 adapter using canonical log-spectral ratios."""
from __future__ import annotations

from functools import lru_cache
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

AUDIO_CARRIER_SAMPLES = 262_144
AUDIO_DEFAULT_SAMPLE_RATE = 48_000
AUDIO_MIN_FREQUENCY_HZ = 300.0
AUDIO_MAX_FREQUENCY_HZ = 12_000.0
AUDIO_EPSILON = 1e-12


def _validate_audio(audio: Any) -> np.ndarray:
    samples = np.asarray(audio)
    if samples.ndim != 1 or samples.dtype != np.int16:
        raise ValueError("audio carrier must be a mono int16 PCM array")
    if samples.size < AUDIO_CARRIER_SAMPLES:
        raise ValueError(f"audio carrier needs at least {AUDIO_CARRIER_SAMPLES} samples")
    return samples


def _snr(reference: np.ndarray, test: np.ndarray) -> float:
    ref = reference.astype(np.float64)
    error = ref - test.astype(np.float64)
    noise = float(np.sum(error * error))
    if noise == 0.0:
        return float("inf")
    signal = float(np.sum(ref * ref))
    return float("-inf") if signal <= 0.0 else float(10.0 * np.log10(signal / noise))


@lru_cache(maxsize=16)
def audio_frequency_pairs(sample_count: int, sample_rate: int) -> np.ndarray:
    n = int(sample_count)
    sr = int(sample_rate)
    lower = max(1, int(np.ceil(AUDIO_MIN_FREQUENCY_HZ * n / sr)))
    upper_hz = min(AUDIO_MAX_FREQUENCY_HZ, 0.45 * sr)
    upper = min(n // 2 - 1, int(np.floor(upper_hz * n / sr)))
    required = 2 * PAYLOAD_BITS
    if upper - lower + 1 < required:
        raise ValueError("sampling configuration exposes too few spectral bins")
    selected = np.linspace(lower, upper, required, dtype=np.int64)
    if np.unique(selected).size != required:
        raise RuntimeError("audio carrier selection produced duplicate bins")
    pairs = selected.reshape(PAYLOAD_BITS, 2)
    pairs.setflags(write=False)
    return pairs


class AudioSpectralAdapter(CarrierAdapter):
    declaration = AdapterDeclaration(
        adapter_id="audio_log_ratio_msscp_v25",
        media_type="audio",
        analysis_space="normalized log-ratio of public rFFT magnitude pairs",
        synthesis_constraint="phase-preserving symmetric pair projection and PCM16 quantization",
    )

    def __init__(
        self,
        *,
        profile: CanonicalProfile = DEFAULT_PROFILE,
        sample_rate: int = AUDIO_DEFAULT_SAMPLE_RATE,
    ) -> None:
        self.profile = profile
        self.delta = float(profile.canonical_delta)
        self.scale = float(profile.audio_coordinate_scale)
        self.sample_rate = int(sample_rate)
        if self.delta <= 0.0 or self.scale <= 0.0 or self.sample_rate <= 0:
            raise ValueError("audio adapter parameters must be positive")

    def _spectrum(self, media: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        samples = _validate_audio(media)
        carrier = samples[:AUDIO_CARRIER_SAMPLES].astype(np.float64) / 32768.0
        spectrum = np.fft.rfft(carrier)
        magnitude = np.abs(spectrum)
        phase = np.divide(spectrum, magnitude, out=np.ones_like(spectrum), where=magnitude > AUDIO_EPSILON)
        return samples, magnitude, phase

    def analyze(self, media: Any) -> np.ndarray:
        _samples, magnitude, _phase = self._spectrum(media)
        pairs = audio_frequency_pairs(AUDIO_CARRIER_SAMPLES, self.sample_rate)
        left = np.log(magnitude[pairs[:, 0]] + AUDIO_EPSILON)
        right = np.log(magnitude[pairs[:, 1]] + AUDIO_EPSILON)
        return (left - right) / self.scale

    def embed(self, media: Any, bits: np.ndarray, *, verify_clean: bool = True) -> AdapterEmbedding:
        original, magnitude, phase = self._spectrum(media)
        pairs = audio_frequency_pairs(AUDIO_CARRIER_SAMPLES, self.sample_rate)
        left_idx, right_idx = pairs[:, 0], pairs[:, 1]
        left_log = np.log(magnitude[left_idx] + AUDIO_EPSILON)
        right_log = np.log(magnitude[right_idx] + AUDIO_EPSILON)
        source = (left_log - right_log) / self.scale
        projection = project_coordinates(source, bits, delta=self.delta)
        target_difference = projection.coordinates * self.scale
        centers = 0.5 * (left_log + right_log)

        projected_magnitude = magnitude.copy()
        projected_magnitude[left_idx] = np.maximum(np.exp(centers + 0.5 * target_difference) - AUDIO_EPSILON, 0.0)
        projected_magnitude[right_idx] = np.maximum(np.exp(centers - 0.5 * target_difference) - AUDIO_EPSILON, 0.0)
        projected_spectrum = phase * projected_magnitude
        marked_float = np.fft.irfft(projected_spectrum, n=AUDIO_CARRIER_SAMPLES)
        peak = float(np.max(np.abs(marked_float)))
        # Do not apply a global gain change merely to create headroom: the host
        # may already use the full PCM range, and scaling the complete signal
        # creates much more distortion than saturating a small number of peaks.
        # The log-ratio coordinates are gain invariant, so deterministic PCM
        # clipping is the validity projection used by this adapter.
        global_scale = 1.0
        clipped_sample_fraction = float(np.mean(np.abs(marked_float) > (32767.0 / 32768.0)))

        marked = original.copy()
        marked[:AUDIO_CARRIER_SAMPLES] = np.clip(
            np.rint(marked_float * 32768.0), -32768, 32767
        ).astype(np.int16)
        observed = self.analyze(marked)
        recovered = extract_bits(observed, delta=self.delta)
        clean_ber = float(np.mean(recovered != bits))
        if verify_clean and clean_ber != 0.0:
            raise RuntimeError(f"audio canonical clean verification failed with BER={clean_ber:.6f}")
        return AdapterEmbedding(
            marked_media=marked,
            target_coordinates=projection.coordinates,
            observed_coordinates=observed,
            metadata={
                "mapping": self.declaration.analysis_space,
                "adapter_id": self.declaration.adapter_id,
                "coordinate_scale": self.scale,
                "canonical_delta": self.delta,
                "carrier_samples": AUDIO_CARRIER_SAMPLES,
                "sample_rate": self.sample_rate,
                "frequency_pairs": PAYLOAD_BITS,
                "payload_repeated": False,
                "error_correction": False,
                "global_scale": global_scale,
                "prequantization_peak": peak,
                "clipped_sample_fraction": clipped_sample_fraction,
                "profile": self.profile.to_dict(),
            },
            diagnostics={
                "projection": "shared canonical parity-coset on gain-invariant log ratios",
                "target_displacement_linf": float(np.max(np.abs(projection.displacement))),
            },
            quality={"snr_db": _snr(original, marked), "clean_ber": clean_ber},
        )


__all__ = [
    "AUDIO_CARRIER_SAMPLES",
    "AUDIO_DEFAULT_SAMPLE_RATE",
    "AUDIO_MIN_FREQUENCY_HZ",
    "AUDIO_MAX_FREQUENCY_HZ",
    "audio_frequency_pairs",
    "AudioSpectralAdapter",
]
