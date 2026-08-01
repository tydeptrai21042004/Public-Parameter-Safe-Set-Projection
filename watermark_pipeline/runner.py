"""One common benchmark for normal attacks and real-life user journeys."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .evaluation_policy import (
    DETECTION_Z_THRESHOLD,
    RECOVERY_BER_THRESHOLD,
    enrich_result_frame,
    summarize_results,
)


from watermark_pipeline.evaluation.source_attacks.bridge import (  # noqa: E402
    apply_source_attack,
    attack_source_sha256,
    source_attack_suite,
)
from watermark_pipeline.realworld.channels import apply_user_scenario  # noqa: E402
from watermark_pipeline.realworld.scenarios import select_scenarios  # noqa: E402
from watermark_pipeline.realworld.types import MediaAsset  # noqa: E402
from watermark_pipeline.shared.io import load_host_rgb, load_watermark_binary  # noqa: E402
from watermark_pipeline.shared.metrics import ber, nc, ncc, psnr, ssim  # noqa: E402
from watermark_pipeline.registry import build_methods  # noqa: E402


def _metric_row(
    *,
    method_id: str,
    method_name: str,
    track: str,
    case_id: str,
    host,
    observed,
    watermark,
    extracted,
    embed_seconds: float,
    extract_seconds: float,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "method_id": method_id,
        "method_name": method_name,
        "track": track,
        "case_id": case_id,
        "psnr": psnr(host, observed),
        "ssim": ssim(host, observed),
        "nc": nc(watermark, extracted),
        "ncc": ncc(watermark, extracted),
        "ber": ber(watermark, extracted),
        "bit_accuracy": 1.0 - ber(watermark, extracted),
        "embed_seconds": float(embed_seconds),
        "extract_seconds": float(extract_seconds),
        **(metadata or {}),
    }



def run_unified_image_pipeline(
    *,
    host_path: str | Path,
    watermark_path: str | Path,
    output_dir: str | Path,
    selected_methods: list[str] | None = None,
    normal_attack_preset: str = "lite",
    journey_selector: str | Iterable[str] = "all",
    proposal_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the same host, payload, attack source, and journey definitions for all methods."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    host = load_host_rgb(host_path)
    watermark = load_watermark_binary(watermark_path)
    methods = build_methods(selected_methods, proposal_options=proposal_options)
    attacks = source_attack_suite(normal_attack_preset, include_none=False)
    scenarios = select_scenarios(journey_selector, media_type="image")

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for method_id, method in methods.items():
        try:
            started = time.perf_counter()
            marked, key = method.embed(host, watermark)
            embed_seconds = time.perf_counter() - started

            started = time.perf_counter()
            clean = method.extract(marked, key, host_rgb=host)
            extract_seconds = time.perf_counter() - started
            rows.append(
                _metric_row(
                    method_id=method_id,
                    method_name=method.name,
                    track="clean",
                    case_id="no_attack",
                    host=host,
                    observed=marked,
                    watermark=watermark,
                    extracted=clean,
                    embed_seconds=embed_seconds,
                    extract_seconds=extract_seconds,
                )
            )

            for attack in attacks:
                try:
                    attacked = apply_source_attack(marked, attack)
                    started = time.perf_counter()
                    extracted = method.extract(attacked, key, host_rgb=host)
                    extract_seconds = time.perf_counter() - started
                    rows.append(
                        _metric_row(
                            method_id=method_id,
                            method_name=method.name,
                            track="normal_attack",
                            case_id=attack.name,
                            host=host,
                            observed=attacked,
                            watermark=watermark,
                            extracted=extracted,
                            embed_seconds=embed_seconds,
                            extract_seconds=extract_seconds,
                            metadata={
                                "attack_group": attack.group,
                                "attack_params": json.dumps(attack.params, sort_keys=True),
                            },
                        )
                    )
                except Exception as exc:
                    failures.append(
                        {
                            "method_id": method_id,
                            "track": "normal_attack",
                            "case_id": attack.name,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )

            marked_asset = MediaAsset(
                asset_id=f"{Path(host_path).stem}__{method_id}",
                media_type="image",
                units=(marked,),
                unit_ids=("image",),
            )
            for scenario in scenarios:
                try:
                    received_asset, trace = apply_user_scenario(marked_asset, scenario)
                    received = received_asset.units[0]
                    started = time.perf_counter()
                    extracted = method.extract(received, key, host_rgb=host)
                    extract_seconds = time.perf_counter() - started
                    rows.append(
                        _metric_row(
                            method_id=method_id,
                            method_name=method.name,
                            track="real_life_journey",
                            case_id=scenario.scenario_id,
                            host=host,
                            observed=received,
                            watermark=watermark,
                            extracted=extracted,
                            embed_seconds=embed_seconds,
                            extract_seconds=extract_seconds,
                            metadata={
                                "journey_category": scenario.category,
                                "expected_outcome": scenario.expected_outcome,
                                "journey_trace": json.dumps(trace, sort_keys=True),
                            },
                        )
                    )
                except Exception as exc:
                    failures.append(
                        {
                            "method_id": method_id,
                            "track": "real_life_journey",
                            "case_id": scenario.scenario_id,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
        except Exception as exc:
            failures.append(
                {
                    "method_id": method_id,
                    "track": "embed_or_clean",
                    "case_id": "embed_or_clean",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    frame = enrich_result_frame(pd.DataFrame(rows))
    summary = summarize_results(frame)
    frame.to_csv(output_dir / "unified_per_case_results.csv", index=False)
    summary.to_csv(output_dir / "unified_summary.csv", index=False)

    manifest = {
        "schema_version": 2,
        "host": str(host_path),
        "watermark": str(watermark_path),
        "method_ids": list(methods),
        "normal_attack_preset": normal_attack_preset,
        "normal_attack_ids": [attack.name for attack in attacks],
        "normal_attack_source_sha256": attack_source_sha256(),
        "journey_ids": [scenario.scenario_id for scenario in scenarios],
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
        "failures": failures,
    }
    (output_dir / "unified_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return {
        "results": frame,
        "summary": summary,
        "failures": failures,
        "manifest": manifest,
    }


__all__ = ["run_unified_image_pipeline"]
