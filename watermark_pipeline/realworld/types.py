from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol

import numpy as np

MediaType = Literal["image", "document_pages", "video_frames", "audio", "generic"]
DecisionPolicy = Literal["all_units", "majority_units", "any_unit"]
ExpectedOutcome = Literal["recover", "detect", "reject"]


@dataclass(frozen=True)
class JourneyStep:
    operation: str
    params: dict[str, Any] = field(default_factory=dict)
    actor_action: str = ""


@dataclass(frozen=True)
class UserScenario:
    scenario_id: str
    display_name: str
    actor: str
    user_goal: str
    supported_media: tuple[str, ...]
    steps: tuple[JourneyStep, ...]
    expected_outcome: ExpectedOutcome = "recover"
    category: str = "benign_distribution"
    description: str = ""


@dataclass
class MediaAsset:
    asset_id: str
    media_type: str
    units: tuple[np.ndarray, ...]
    unit_ids: tuple[str, ...]
    decision_policy: DecisionPolicy = "all_units"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.units:
            raise ValueError("A media asset must contain at least one unit")
        if len(self.units) != len(self.unit_ids):
            raise ValueError("units and unit_ids must have the same length")


@dataclass
class EmbeddedAsset:
    original: MediaAsset
    marked: MediaAsset
    keys: tuple[Any, ...]
    embed_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class UnitRecovery:
    unit_id: str
    recovered_payload: Any | None
    watermark_metrics: dict[str, Any]
    detection: dict[str, Any]
    extract_seconds: float
    status: str = "ok"
    error: str | None = None


@dataclass
class AssetRecovery:
    unit_results: tuple[UnitRecovery, ...]
    aggregate: dict[str, Any]


class RealWorldMethodPlugin(Protocol):
    method_id: str
    display_name: str
    method_kind: str
    blindness_tier: str
    fidelity_tier: str
    supported_media: tuple[str, ...]

    def embed_asset(
        self,
        asset: MediaAsset,
        payload: Any,
        *,
        seed: int,
    ) -> EmbeddedAsset:
        ...

    def recover_asset(
        self,
        received: MediaAsset,
        embedded: EmbeddedAsset,
        expected_payload: Any,
    ) -> AssetRecovery:
        ...

    def wrong_key_asset(self, embedded: EmbeddedAsset) -> EmbeddedAsset | None:
        ...


ChannelOperation = Callable[[np.ndarray, dict[str, Any]], np.ndarray]


__all__ = [
    "MediaType",
    "DecisionPolicy",
    "ExpectedOutcome",
    "JourneyStep",
    "UserScenario",
    "MediaAsset",
    "EmbeddedAsset",
    "UnitRecovery",
    "AssetRecovery",
    "RealWorldMethodPlugin",
    "ChannelOperation",
]
