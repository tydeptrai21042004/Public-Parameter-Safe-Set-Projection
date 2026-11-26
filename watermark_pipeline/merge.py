"""Merge resumable per-method unified benchmark results."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from .evaluation_policy import (
    DETECTION_Z_THRESHOLD,
    RECOVERY_BER_THRESHOLD,
    enrich_result_frame,
    summarize_results,
)


def _collect(root: Path) -> tuple[list[pd.DataFrame], list[dict]]:
    frames: list[pd.DataFrame] = []
    manifests: list[dict] = []
    for result_file in sorted(root.glob("*/unified_per_case_results.csv")):
        frame = pd.read_csv(result_file)
        manifest_file = result_file.with_name("unified_manifest.json")
        if manifest_file.is_file():
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            manifests.append(manifest)
            frame["host_id"] = manifest.get("host", str(result_file.parent))
            frame["watermark_id"] = manifest.get("watermark", str(result_file.parent))
            frame["attack_source"] = manifest.get("normal_attack_source_sha256", "unknown")
        else:
            frame["host_id"] = str(result_file.parent)
            frame["watermark_id"] = str(result_file.parent)
            frame["attack_source"] = "unknown"
        frames.append(frame)
    return frames, manifests


def merge_isolated_results(
    *,
    part_roots: Iterable[str | Path],
    output_dir: str | Path,
) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    manifests: list[dict] = []
    for root_value in part_roots:
        found_frames, found_manifests = _collect(Path(root_value))
        frames.extend(found_frames)
        manifests.extend(found_manifests)
    if not frames:
        raise ValueError("No isolated result files were found")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(
        subset=["host_id", "watermark_id", "attack_source", "method_id", "track", "case_id"], keep="last"
    ).sort_values(["method_id", "track", "case_id"])
    combined = enrich_result_frame(combined)
    summary = summarize_results(combined)
    per_case = output / "unified_per_case_results.csv"
    summary_path = output / "unified_summary.csv"
    combined.to_csv(per_case, index=False)
    summary.to_csv(summary_path, index=False)

    method_ids = sorted(combined["method_id"].unique().tolist())
    failure_rows = [failure for manifest in manifests for failure in manifest.get("failures", [])]
    normal_ids = sorted(
        combined.loc[combined["track"] == "normal_attack", "case_id"].unique().tolist()
    )
    journey_ids = sorted(
        combined.loc[combined["track"] == "real_life_journey", "case_id"].unique().tolist()
    )
    manifest = {
        "schema_version": 2,
        "execution_mode": "isolated_resumable_per_method",
        "method_ids": method_ids,
        "method_count": len(method_ids),
        "row_count": int(len(combined)),
        "normal_attack_ids": normal_ids,
        "journey_ids": journey_ids,
        "failures": failure_rows,
        "source_manifests": len(manifests),
        "journey_disclosure": (
            "Deterministic workflow proxies; not exact reverse-engineered models "
            "of named commercial platforms."
        ),
        "recovery_ber_threshold": RECOVERY_BER_THRESHOLD,
        "detection_z_threshold": DETECTION_Z_THRESHOLD,
        "detection_policy": (
            "5-sigma screening against an independent 4096-bit fair-null model; "
            "empirical wrong-key calibration remains required for a final detector."
        ),
    }
    (output / "unified_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return {"results": combined, "summary": summary, "manifest": manifest}


__all__ = ["merge_isolated_results"]
