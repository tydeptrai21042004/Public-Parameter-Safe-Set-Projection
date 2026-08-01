"""Frozen one-step profile for the cross-media MSSCP-Journey pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .coset import DEFAULT_CANONICAL_DELTA


@dataclass(frozen=True)
class CanonicalProfile:
    """One public maximal safe-set period with fixed unit-conversion maps."""

    profile_id: str = "msscp_v25_one_step"
    embedding_step: float = DEFAULT_CANONICAL_DELTA
    image_coordinate_scale: float = 1.0
    video_coordinate_scale: float = 88.0 / DEFAULT_CANONICAL_DELTA
    audio_coordinate_scale: float = 0.70 / DEFAULT_CANONICAL_DELTA
    binary_coordinate_scale: float = 8.0 / DEFAULT_CANONICAL_DELTA
    payload_bits: int = 4096

    @property
    def independent_medium_steps(self) -> bool:
        return False

    @property
    def canonical_delta(self) -> float:
        return float(self.embedding_step)

    @property
    def image_native_cell(self) -> float:
        return self.embedding_step * self.image_coordinate_scale

    @property
    def video_native_cell(self) -> float:
        return self.embedding_step * self.video_coordinate_scale

    @property
    def audio_native_cell(self) -> float:
        return self.embedding_step * self.audio_coordinate_scale

    @property
    def binary_native_cell(self) -> float:
        return self.embedding_step * self.binary_coordinate_scale

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.update(
            {
                "canonical_delta": self.canonical_delta,
                "image_native_cell": self.image_native_cell,
                "video_native_cell": self.video_native_cell,
                "audio_native_cell": self.audio_native_cell,
                "binary_native_cell": self.binary_native_cell,
                "independent_medium_steps": False,
            }
        )
        return data


DEFAULT_PROFILE = CanonicalProfile()

__all__ = ["CanonicalProfile", "DEFAULT_PROFILE"]
