from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from watermark_pipeline.evaluation.source_attacks.bridge import apply_source_attack, source_attack_suite
from watermark_pipeline.realworld.channels import apply_user_scenario
from watermark_pipeline.realworld.scenarios import select_scenarios
from watermark_pipeline.realworld.types import MediaAsset
from watermark_pipeline.evaluation_policy import access_profile, score_outcome
from watermark_pipeline.shared.io import load_host_rgb, load_watermark_binary
from watermark_pipeline.shared.metrics import ber, nc, ncc, psnr
from watermark_pipeline.proposal.adapter import MaximalSafeSetProposal
from watermark_pipeline.proposal.msscp_lpfc import DEFAULT_STEP

PROFILES = {"one_step_psnr50": DEFAULT_STEP}


def _row(*, profile, step, host_name, track, case_id, watermark, recovered,
         embed_seconds, extract_seconds, expected_outcome, clean_psnr):
    error = float(ber(watermark, recovered))
    row = {
        "method_id": "proposal_msscp",
        "proposal_profile": profile,
        "proposal_step": step,
        "host_case": host_name,
        "track": track,
        "case_id": case_id,
        "clean_psnr": clean_psnr,
        "nc": float(nc(watermark, recovered)),
        "ncc": float(ncc(watermark, recovered)),
        "ber": error,
        "bit_accuracy": 1.0 - error,
        "embed_seconds": embed_seconds,
        "extract_seconds": extract_seconds,
        **access_profile("proposal_msscp"),
        **score_outcome(ber=error, track=track, expected_outcome=expected_outcome),
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/proposal_multihost_v25")
    parser.add_argument("--normal-preset", default="lite")
    args = parser.parse_args()

    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    watermark = load_watermark_binary(ROOT / "data" / "watermark" / "wm.png")
    hosts = sorted((ROOT / "data" / "host").glob("*.bmp"))
    attacks = source_attack_suite(args.normal_preset, include_none=False)
    scenarios = select_scenarios("all", media_type="image")

    rows = []
    failures = []
    for profile, step in PROFILES.items():
        method = MaximalSafeSetProposal(verify_clean=True)
        for host_path in hosts:
            host = load_host_rgb(host_path)
            try:
                started = time.perf_counter()
                marked, key = method.embed(host, watermark)
                embed_seconds = time.perf_counter() - started
                clean_psnr = float(psnr(host, marked))

                started = time.perf_counter()
                recovered = method.extract(marked, key)
                extract_seconds = time.perf_counter() - started
                rows.append(_row(
                    profile=profile, step=step, host_name=host_path.name,
                    track="clean", case_id="no_attack", watermark=watermark,
                    recovered=recovered, embed_seconds=embed_seconds,
                    extract_seconds=extract_seconds, expected_outcome="recover",
                    clean_psnr=clean_psnr,
                ))

                for attack in attacks:
                    try:
                        attacked = apply_source_attack(marked, attack)
                        started = time.perf_counter()
                        recovered = method.extract(attacked, key)
                        extract_seconds = time.perf_counter() - started
                        rows.append(_row(
                            profile=profile, step=step, host_name=host_path.name,
                            track="normal_attack", case_id=attack.name,
                            watermark=watermark, recovered=recovered,
                            embed_seconds=embed_seconds, extract_seconds=extract_seconds,
                            expected_outcome="recover", clean_psnr=clean_psnr,
                        ))
                    except Exception as exc:
                        failures.append({"profile":profile,"host":host_path.name,"track":"normal_attack","case_id":attack.name,"error":f"{type(exc).__name__}: {exc}"})

                asset = MediaAsset(
                    asset_id=f"{host_path.stem}__{profile}", media_type="image",
                    units=(marked,), unit_ids=("image",),
                )
                for scenario in scenarios:
                    try:
                        received, _trace = apply_user_scenario(asset, scenario)
                        started = time.perf_counter()
                        recovered = method.extract(received.units[0], key)
                        extract_seconds = time.perf_counter() - started
                        rows.append(_row(
                            profile=profile, step=step, host_name=host_path.name,
                            track="real_life_journey", case_id=scenario.scenario_id,
                            watermark=watermark, recovered=recovered,
                            embed_seconds=embed_seconds, extract_seconds=extract_seconds,
                            expected_outcome=scenario.expected_outcome,
                            clean_psnr=clean_psnr,
                        ))
                    except Exception as exc:
                        failures.append({"profile":profile,"host":host_path.name,"track":"real_life_journey","case_id":scenario.scenario_id,"error":f"{type(exc).__name__}: {exc}"})
            except Exception as exc:
                failures.append({"profile":profile,"host":host_path.name,"track":"embed_or_clean","case_id":"embed_or_clean","error":f"{type(exc).__name__}: {exc}"})

    combined = pd.DataFrame(rows)
    combined.to_csv(output / "proposal_multihost_per_case.csv", index=False)
    summary = (
        combined.groupby(["proposal_profile", "proposal_step", "track"], dropna=False)
        .agg(
            hosts=("host_case", "nunique"),
            cases=("case_id", "count"),
            clean_psnr_mean=("clean_psnr", "mean"),
            clean_psnr_min=("clean_psnr", "min"),
            ber_mean=("ber", "mean"),
            ber_max=("ber", "max"),
            bit_accuracy_mean=("bit_accuracy", "mean"),
            outcome_pass_rate=("outcome_pass", "mean"),
            extract_seconds_mean=("extract_seconds", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(output / "proposal_multihost_summary.csv", index=False)
    manifest = {
        "schema_version": 2,
        "method_id": "proposal_msscp",
        "profiles": PROFILES,
        "profile_policy": "One fixed step is used for clean, normal-attack, journey, and cross-media paths; never attack-dependent.",
        "hosts": [host.name for host in hosts],
        "host_count": len(hosts),
        "normal_attack_preset": args.normal_preset,
        "normal_attack_ids": [attack.name for attack in attacks],
        "journey_ids": [scenario.scenario_id for scenario in scenarios],
        "row_count": int(len(combined)),
        "failures": failures,
        "metric_scope": "Clean PSNR is computed once per marked host; attack rows focus on extraction BER/NC/NCC to keep the multi-host validation tractable.",
    }
    (output / "proposal_multihost_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"failures={len(failures)}")


if __name__ == "__main__":
    main()
