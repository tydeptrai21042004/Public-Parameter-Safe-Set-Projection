"""Typed, medium-neutral journey grammar."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SemanticOperation(str, Enum):
    RESAMPLE = "resample"
    LOSSY_ENCODE = "lossy_encode"
    LEVEL_MAP = "level_map"
    LOCAL_FILTER = "local_filter"
    CROP_OR_TRIM = "crop_or_trim"
    CAPTURE = "capture"
    CORRUPT = "corrupt"
    RECONTAINERIZE = "recontainerize"


@dataclass(frozen=True)
class JourneyOperation:
    operation: SemanticOperation
    severity: float
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.severity) <= 1.0:
            raise ValueError("journey severity must be in [0,1]")


@dataclass(frozen=True)
class JourneyTemplate:
    journey_id: str
    display_name: str
    operations: tuple[JourneyOperation, ...]
    expected_outcome: str
    description: str = ""


@dataclass(frozen=True)
class RealizedStep:
    semantic_operation: SemanticOperation
    media_type: str
    severity: float
    implementation_id: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class JourneyExecution:
    journey_id: str
    media_type: str
    output: Any
    trace: tuple[RealizedStep, ...]


__all__ = [
    "SemanticOperation",
    "JourneyOperation",
    "JourneyTemplate",
    "RealizedStep",
    "JourneyExecution",
]
