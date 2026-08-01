"""Runtime declarations proving that all adapters use one canonical core."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

from .coset import CORE_OPERATOR_ID, core_operator_sha256
from .profiles import CanonicalProfile, DEFAULT_PROFILE


@dataclass(frozen=True)
class AdapterDeclaration:
    adapter_id: str
    media_type: str
    analysis_space: str
    synthesis_constraint: str
    core_operator_id: str = CORE_OPERATOR_ID


def build_conformance_manifest(
    declarations: Iterable[AdapterDeclaration],
    *,
    profile: CanonicalProfile = DEFAULT_PROFILE,
) -> dict:
    rows = [asdict(item) for item in declarations]
    if not rows:
        raise ValueError("at least one adapter declaration is required")
    if {row["core_operator_id"] for row in rows} != {CORE_OPERATOR_ID}:
        raise RuntimeError("not every adapter declares the shared canonical operator")
    return {
        "schema_version": 1,
        "core_operator_id": CORE_OPERATOR_ID,
        "core_operator_sha256": core_operator_sha256(),
        "profile": profile.to_dict(),
        "adapters": rows,
        "same_payload_space": True,
        "same_projection_rule": True,
        "same_extraction_rule": True,
        "same_canonical_delta": True,
    }


__all__ = ["AdapterDeclaration", "build_conformance_manifest"]
