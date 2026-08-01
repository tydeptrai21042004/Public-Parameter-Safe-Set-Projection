"""Public semantic journeys shared by every carrier modality."""
from __future__ import annotations

from .grammar import JourneyOperation, JourneyTemplate, SemanticOperation as O

CROSS_MEDIA_JOURNEYS: tuple[JourneyTemplate, ...] = (
    JourneyTemplate(
        journey_id="canonical_archive",
        display_name="Archive and reopen",
        operations=(JourneyOperation(O.RECONTAINERIZE, 0.0),),
        expected_outcome="recover",
        description="Lossless control journey.",
    ),
    JourneyTemplate(
        journey_id="canonical_platform_share",
        display_name="Platform share and download",
        operations=(
            JourneyOperation(O.RESAMPLE, 0.25),
            JourneyOperation(O.LOSSY_ENCODE, 0.35),
            JourneyOperation(O.LOCAL_FILTER, 0.10),
        ),
        expected_outcome="detect",
        description="Resolution/rate normalization followed by lossy delivery and mild postfiltering.",
    ),
    JourneyTemplate(
        journey_id="canonical_capture_repost",
        display_name="Capture and repost",
        operations=(
            JourneyOperation(O.CAPTURE, 0.40),
            JourneyOperation(O.RESAMPLE, 0.20),
            JourneyOperation(O.LOSSY_ENCODE, 0.30),
        ),
        expected_outcome="detect",
        description="A medium-specific capture proxy followed by resampling and lossy redistribution.",
    ),
    JourneyTemplate(
        journey_id="canonical_casual_edit",
        display_name="Casual edit and share",
        operations=(
            JourneyOperation(O.CROP_OR_TRIM, 0.10),
            JourneyOperation(O.LEVEL_MAP, 0.15),
            JourneyOperation(O.LOSSY_ENCODE, 0.25),
        ),
        expected_outcome="detect",
        description="A mild user edit before export or transfer.",
    ),
    JourneyTemplate(
        journey_id="canonical_corruption",
        display_name="Bounded channel corruption",
        operations=(JourneyOperation(O.CORRUPT, 0.20),),
        expected_outcome="detect",
        description="A reproducible medium-specific corruption channel.",
    ),
)


def select_journeys(selector: str = "all") -> tuple[JourneyTemplate, ...]:
    key = str(selector).strip().lower()
    if key in {"all", "default"}:
        return CROSS_MEDIA_JOURNEYS
    wanted = {item.strip() for item in key.split(",") if item.strip()}
    selected = tuple(item for item in CROSS_MEDIA_JOURNEYS if item.journey_id in wanted)
    missing = wanted - {item.journey_id for item in selected}
    if missing:
        raise KeyError(f"unknown journey ids: {sorted(missing)}")
    return selected


__all__ = ["CROSS_MEDIA_JOURNEYS", "select_journeys"]
