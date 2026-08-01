"""Single project-level method registry: ten baselines and one proposal."""
from __future__ import annotations

from watermark_pipeline.baselines.methods import BASELINE_METHOD_IDS, build_baselines
from watermark_pipeline.proposal.adapter import MaximalSafeSetProposal

PROPOSAL_METHOD_ID = "proposal_msscp"
DEFAULT_METHOD_IDS = BASELINE_METHOD_IDS + [PROPOSAL_METHOD_ID]


def _expand(selected: list[str] | None) -> list[str]:
    if selected is None:
        return list(DEFAULT_METHOD_IDS)
    expanded: list[str] = []
    for item in selected:
        if item == "all":
            expanded.extend(DEFAULT_METHOD_IDS)
        elif item == "baselines":
            expanded.extend(BASELINE_METHOD_IDS)
        elif item in {"proposal", "msscp"}:
            expanded.append(PROPOSAL_METHOD_ID)
        else:
            expanded.append(item)
    return list(dict.fromkeys(expanded))


def build_methods(
    selected: list[str] | None = None,
    proposal_options: dict | None = None,
    baseline_modes: dict[str, str] | None = None,
    guo_options: dict | None = None,
    gaata_options: dict | None = None,
):
    selected_ids = _expand(selected)
    missing = [x for x in selected_ids if x not in DEFAULT_METHOD_IDS]
    if missing:
        raise KeyError(f"Unknown method id(s): {missing}. Valid: {DEFAULT_METHOD_IDS}")
    proposal_options = dict(proposal_options or {})
    unsupported = set(proposal_options) - {"verify_clean"}
    if unsupported:
        raise ValueError(f"Unsupported proposal options: {sorted(unsupported)}")
    baseline_ids = [x for x in selected_ids if x in BASELINE_METHOD_IDS]
    built = build_baselines(
        baseline_ids,
        baseline_modes=baseline_modes,
        guo_options=guo_options,
        gaata_options=gaata_options,
    )
    if PROPOSAL_METHOD_ID in selected_ids:
        built[PROPOSAL_METHOD_ID] = MaximalSafeSetProposal(**proposal_options)
    return {method_id: built[method_id] for method_id in selected_ids}


__all__ = [
    "BASELINE_METHOD_IDS", "PROPOSAL_METHOD_ID", "DEFAULT_METHOD_IDS", "build_methods"
]
