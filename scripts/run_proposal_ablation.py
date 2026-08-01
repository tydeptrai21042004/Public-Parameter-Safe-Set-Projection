#!/usr/bin/env python3
"""Run a resumable publication ablation of point, one-sided and maximal safe sets."""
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
    PAPER_ABLATIONS,
    evaluate_configurations,
    summarize_results,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/proposal_ablation_v25"))
    parser.add_argument("--normal-preset", default="lite")
    parser.add_argument("--host-limit", type=int, default=None, help="Smoke-test only; omit for all hosts")
    parser.add_argument("--min-psnr", type=float, default=50.0)
    parser.add_argument("--configs", default="all", help="Comma-separated config IDs or 'all'")
    parser.add_argument("--resume", action="store_true", help="Skip config partitions already on disk")
    args = parser.parse_args()

    selected_ids = {x.strip() for x in args.configs.split(",") if x.strip()}
    configs = list(PAPER_ABLATIONS) if selected_ids == {"all"} else [c for c in PAPER_ABLATIONS if c.config_id in selected_ids]
    unknown = selected_ids - {c.config_id for c in PAPER_ABLATIONS} if selected_ids != {"all"} else set()
    if unknown or not configs:
        raise SystemExit(f"Unknown/empty configs: {sorted(unknown)}; valid={[c.config_id for c in PAPER_ABLATIONS]}")

    output = ROOT / args.output
    partitions = output / "partitions"
    partitions.mkdir(parents=True, exist_ok=True)
    hosts = sorted((ROOT / "data" / "host").glob("*.bmp"))
    if args.host_limit is not None:
        hosts = hosts[: max(1, args.host_limit)]

    all_failures: list[dict] = []
    for config in configs:
        part = partitions / f"{config.config_id}.csv"
        fail_part = partitions / f"{config.config_id}_failures.json"
        if args.resume and part.exists():
            print(f"skip completed {config.config_id}")
            continue
        per_case, failures = evaluate_configurations(
            root=ROOT,
            configurations=[config],
            normal_preset=args.normal_preset,
            host_paths=hosts,
        )
        per_case.to_csv(part, index=False)
        fail_part.write_text(json.dumps(failures, indent=2), encoding="utf-8")
        print(f"completed {config.config_id}: rows={len(per_case)} failures={len(failures)}")

    frames = [pd.read_csv(path) for path in sorted(partitions.glob("*.csv")) if not path.name.endswith("_failures.csv")]
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    for path in partitions.glob("*_failures.json"):
        all_failures.extend(json.loads(path.read_text(encoding="utf-8")))
    summary = summarize_results(combined, minimum_psnr=args.min_psnr, expected_host_count=len(hosts))
    combined.to_csv(output / "ablation_per_case.csv", index=False)
    summary.to_csv(output / "ablation_summary.csv", index=False)
    manifest = {
        "schema_version": 2,
        "experiment": "MSSCP paper ablation",
        "configurations": [config.to_dict() for config in PAPER_ABLATIONS],
        "normal_preset": args.normal_preset,
        "hosts": [path.name for path in hosts],
        "minimum_psnr": args.min_psnr,
        "selection_policy": "clean exact and minimum PSNR constraint, then minimum combined attacked BER",
        "resumable_partitions": True,
        "failures": all_failures,
    }
    (output / "ablation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"failures={len(all_failures)}")


if __name__ == "__main__":
    main()
