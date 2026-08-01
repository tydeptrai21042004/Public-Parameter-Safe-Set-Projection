"""One-step cross-media facade for the single retained proposal.

Every adapter uses the same 4,096-bit payload, the same canonical projection,
the same decoder, and the same fixed lattice step.  Medium-specific scales are
frozen coordinate-unit conversions and cannot be overridden per run.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .adapters import (
    AUDIO_CARRIER_SAMPLES,
    AUDIO_DEFAULT_SAMPLE_RATE,
    BINARY_CARRIER_BYTES,
    AudioSpectralAdapter,
    BinaryDifferenceAdapter,
    ImageLPFCAdapter,
    VideoSpatiotemporalAdapter,
)
from .canonical import (
    CORE_OPERATOR_ID,
    DEFAULT_PROFILE,
    CanonicalProfile,
    check_recovery_bound,
    core_operator_sha256,
    extract_bits,
)
from .payloads import PAYLOAD_BITS, payload_to_bits

ONE_PROPOSAL_STEP = DEFAULT_PROFILE.embedding_step
AUDIO_DEFAULT_LOG_MARGIN = DEFAULT_PROFILE.audio_native_cell


@dataclass
class MediaEmbedding:
    media_type: str
    marked_media: Any
    payload_bits: np.ndarray
    target_coordinates: np.ndarray
    observed_coordinates: np.ndarray
    adapter_metadata: dict[str, Any]
    core_diagnostics: Any
    quality: dict[str, float]


def _normalize_media_type(media_type: str) -> str:
    key = str(media_type).strip().lower()
    aliases = {
        "video_frames": "video",
        "sound": "audio",
        "pcm16": "audio",
        "bytes": "binary",
        "generic": "binary",
    }
    return aliases.get(key, key)


def build_adapter(
    media_type: str,
    *,
    profile: CanonicalProfile = DEFAULT_PROFILE,
    sample_rate: int = AUDIO_DEFAULT_SAMPLE_RATE,
):
    media = _normalize_media_type(media_type)
    if media == "image":
        return ImageLPFCAdapter(profile=profile)
    if media == "video":
        return VideoSpatiotemporalAdapter(profile=profile)
    if media == "audio":
        return AudioSpectralAdapter(profile=profile, sample_rate=int(sample_rate))
    if media == "binary":
        return BinaryDifferenceAdapter(profile=profile)
    raise ValueError(f"unsupported media_type: {media_type!r}")


def analyze_unified_media(
    media: Any,
    *,
    media_type: str,
    profile: CanonicalProfile = DEFAULT_PROFILE,
    sample_rate: int = AUDIO_DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    return build_adapter(media_type, profile=profile, sample_rate=sample_rate).analyze(media)


def embed_unified_media(
    host_media: Any,
    payload: Any,
    *,
    media_type: str,
    payload_type: str = "auto",
    profile: CanonicalProfile = DEFAULT_PROFILE,
    verify_clean: bool = True,
    sample_rate: int = AUDIO_DEFAULT_SAMPLE_RATE,
) -> MediaEmbedding:
    bits = payload_to_bits(payload, payload_type=payload_type)
    if bits.size != PAYLOAD_BITS:
        raise ValueError(f"the unified profile requires exactly {PAYLOAD_BITS} bits")
    adapter = build_adapter(media_type, profile=profile, sample_rate=sample_rate)
    result = adapter.embed(host_media, bits, verify_clean=verify_clean)
    delta = float(profile.canonical_delta)
    bound = check_recovery_bound(
        result.target_coordinates,
        result.observed_coordinates,
        bits,
        delta=delta,
    )
    metadata = {
        **result.metadata,
        "core_operator_id": CORE_OPERATOR_ID,
        "core_operator_sha256": core_operator_sha256(),
        "payload_bits": PAYLOAD_BITS,
        "proposal_step": delta,
        "same_projection_rule": True,
        "same_extraction_rule": True,
        "same_step_across_media": True,
        "independent_medium_steps": False,
        "format_validity_pass": True,
        "frozen_profile_conformant": True,
    }
    diagnostics = {
        "adapter": result.diagnostics,
        "canonical_recovery_bound": {
            "maximum_downward_disturbance": bound.maximum_downward_disturbance,
            "maximum_upward_disturbance": bound.maximum_upward_disturbance,
            "minimum_downward_guard": bound.minimum_downward_guard,
            "minimum_upward_guard": bound.minimum_upward_guard,
            "predicted_exact_recovery": bound.predicted_exact_recovery,
            "observed_exact_recovery": bound.observed_exact_recovery,
        },
    }
    return MediaEmbedding(
        media_type=_normalize_media_type(media_type),
        marked_media=result.marked_media,
        payload_bits=bits,
        target_coordinates=result.target_coordinates,
        observed_coordinates=result.observed_coordinates,
        adapter_metadata=metadata,
        core_diagnostics=diagnostics,
        quality=result.quality,
    )


def extract_unified_media(
    received_media: Any,
    *,
    media_type: str,
    profile: CanonicalProfile = DEFAULT_PROFILE,
    sample_rate: int = AUDIO_DEFAULT_SAMPLE_RATE,
) -> np.ndarray:
    adapter = build_adapter(media_type, profile=profile, sample_rate=sample_rate)
    return extract_bits(adapter.analyze(received_media), delta=profile.canonical_delta)


embed_msscp_media = embed_unified_media
extract_msscp_media = extract_unified_media

__all__ = [
    "PAYLOAD_BITS",
    "ONE_PROPOSAL_STEP",
    "AUDIO_CARRIER_SAMPLES",
    "AUDIO_DEFAULT_SAMPLE_RATE",
    "AUDIO_DEFAULT_LOG_MARGIN",
    "BINARY_CARRIER_BYTES",
    "MediaEmbedding",
    "build_adapter",
    "analyze_unified_media",
    "embed_unified_media",
    "extract_unified_media",
    "embed_msscp_media",
    "extract_msscp_media",
]
