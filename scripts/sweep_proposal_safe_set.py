#!/usr/bin/env python3
"""Run a resumable fixed MSSCP period/half-width hyperparameter sweep."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from watermark_pipeline.proposal.research import (
    build_symmetric_grid,
    evaluate_configurations,
    parse_float_list,
    summarize_results,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deltas", default="14.35,14.425,14.475,14.5,14.55")
    parser.add_argument("--half-widths", default="0.075,0.080,0.085,0.090")
    parser.add_argument("--output", type=Path, default=Path("results/proposal_sweep_v25"))
    parser.add_argument("--normal-preset", default="lite")
    parser.add_argument("--host-limit", type=int, default=None, help="Smoke-test only; omit for all hosts")
    parser.add_argument("--min-psnr", type=float, default=50.0)
    parser.add_argument("--clean-only", action="store_true", help="Fast feasibility scan without attacks/journeys")
    parser.add_argument("--resume", action="store_true", help="Skip completed configuration partitions")
    args = parser.parse_args()

    configs = build_symmetric_grid(parse_float_list(args.deltas), parse_float_list(args.half_widths))
    hosts = sorted((ROOT / "data" / "host").glob("*.bmp"))
    if args.host_limit is not None:
        hosts = hosts[: max(1, args.host_limit)]
    output = ROOT / args.output
    partitions = output / "partitions"
    partitions.mkdir(parents=True, exist_ok=True)

    for config in configs:
        suffix = "clean" if args.clean_only else "full"
        part = partitions / f"{config.config_id}__{suffix}.csv"
        failure_path = partitions / f"{config.config_id}__{suffix}_failures.json"
        if args.resume and part.exists():
            print(f"skip completed {config.config_id} ({suffix})")
            continue
        per_case, failures = evaluate_configurations(
            root=ROOT,
            configurations=[config],
            normal_preset=args.normal_preset,
            host_paths=hosts,
            include_normal_attacks=not args.clean_only,
            include_journeys=not args.clean_only,
        )
        per_case.to_csv(part, index=False)
        failure_path.write_text(json.dumps(failures, indent=2), encoding="utf-8")
        print(f"completed {config.config_id} ({suffix}): rows={len(per_case)} failures={len(failures)}")

    suffix = "clean" if args.clean_only else "full"
    frames = [pd.read_csv(path) for path in sorted(partitions.glob(f"*__{suffix}.csv"))]
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    failures: list[dict] = []
    for path in partitions.glob(f"*__{suffix}_failures.json"):
        failures.extend(json.loads(path.read_text(encoding="utf-8")))
    summary = summarize_results(combined, minimum_psnr=args.min_psnr, expected_host_count=len(hosts))
    combined.to_csv(output / f"sweep_{suffix}_per_case.csv", index=False)
    summary.to_csv(output / f"sweep_{suffix}_summary.csv", index=False)
    best = summary[(summary.feasible) & summary.selection_rank.eq(1)]
    manifest = {
        "schema_version": 2,
        "experiment": "MSSCP fixed pre-attack hyperparameter sweep",
        "mode": suffix,
        "grid": [config.to_dict() for config in configs],
        "hosts": [path.name for path in hosts],
        "normal_preset": args.normal_preset,
        "minimum_psnr": args.min_psnr,
        "selection_policy": "reject non-exact clean or minimum PSNR below threshold; rank remaining by combined attacked BER",
        "best_feasible": None if best.empty else best.iloc[0].to_dict(),
        "resumable_partitions": True,
        "failures": failures,
    }
    (output / f"sweep_{suffix}_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=float), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(f"failures={len(failures)}")


if __name__ == "__main__":
    main()
