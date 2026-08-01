"""Unified image benchmark for ten baselines and the single V21 proposal."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from watermark_pipeline.shared.attacks import apply_attack, default_attack_suite
from watermark_pipeline.shared.io import (
    list_image_files,
    load_host_rgb,
    load_watermark_binary,
    save_image,
)
from watermark_pipeline.shared.metrics import ber, nc, ncc, psnr, ssim
from watermark_pipeline.registry import BASELINE_METHOD_IDS, DEFAULT_METHOD_IDS, build_methods


def _method_selection(value: str | list[str] | None) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, list):
        return value
    parts = [part.strip() for part in value.split(",") if part.strip()]
    return parts or None


def _result_row(
    *,
    method_id: str,
    method_name: str,
    image: str,
    attack: str,
    phase: str,
    host,
    observed,
    watermark,
    extracted,
    embed_time: float,
    extract_time: float,
) -> dict[str, Any]:
    return {
        "method_id": method_id,
        "method_name": method_name,
        "image": image,
        "attack": attack,
        "phase": phase,
        "psnr": psnr(host, observed),
        "ssim": ssim(host, observed),
        "nc": nc(watermark, extracted),
        "ncc": ncc(watermark, extracted),
        "ber": ber(watermark, extracted),
        "embed_time_sec": float(embed_time),
        "extract_time_sec": float(extract_time),
    }


def _write_outputs(rows: list[dict[str, Any]], failures: list[dict[str, Any]], output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "per_image_attack_results.csv", index=False)

    if frame.empty:
        summary = pd.DataFrame()
        comparison = pd.DataFrame()
    else:
        summary = (
            frame.groupby(["method_id", "method_name", "phase"], dropna=False)
            .agg(
                samples=("attack", "count"),
                psnr_mean=("psnr", "mean"),
                ssim_mean=("ssim", "mean"),
                nc_mean=("nc", "mean"),
                ncc_mean=("ncc", "mean"),
                ber_mean=("ber", "mean"),
                embed_time_mean_sec=("embed_time_sec", "mean"),
                extract_time_mean_sec=("extract_time_sec", "mean"),
            )
            .reset_index()
        )
        comparison = summary.pivot(
            index=["method_id", "method_name"],
            columns="phase",
            values=["psnr_mean", "nc_mean", "ncc_mean", "ber_mean"],
        )
        comparison.columns = [f"{metric}_{phase}" for metric, phase in comparison.columns]
        comparison = comparison.reset_index()

    summary.to_csv(output_dir / "summary_by_method_phase.csv", index=False)
    comparison.to_csv(
        output_dir / "compare_psnr_nc_ber_ncc_before_after_attack.csv", index=False
    )
    (output_dir / "failures.json").write_text(
        json.dumps(failures, indent=2), encoding="utf-8"
    )
    return frame, summary, comparison


def run_benchmark(
    *,
    host_dir: str | Path,
    watermark_path: str | Path,
    output_dir: str | Path,
    selected_methods: list[str] | None = None,
    max_images: int | None = None,
    save_outputs: bool = True,
    invert_watermark: bool = False,
    attack_preset: str = "lite",
    proposal_options: dict[str, Any] | None = None,
    baseline_modes: dict[str, str] | None = None,
    guo_options: dict[str, Any] | None = None,
    gaata_options: dict[str, Any] | None = None,
):
    """Run every selected method through exactly the same normal attack list."""
    output_dir = Path(output_dir)
    hosts = list_image_files(host_dir)
    if max_images is not None:
        hosts = hosts[: int(max_images)]
    if not hosts:
        raise ValueError(f"No host images found in {host_dir}")

    methods = build_methods(
        selected_methods,
        proposal_options=proposal_options,
        baseline_modes=baseline_modes,
        guo_options=guo_options,
        gaata_options=gaata_options,
    )
    watermark = load_watermark_binary(watermark_path, invert=invert_watermark)
    attacks = default_attack_suite(include_none=True, preset=attack_preset)

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for method_id, method in methods.items():
        for host_path in hosts:
            host = load_host_rgb(host_path)
            try:
                started = time.perf_counter()
                marked, key = method.embed(host, watermark)
                embed_time = time.perf_counter() - started

                started = time.perf_counter()
                clean = method.extract(marked, key, host_rgb=host)
                clean_extract_time = time.perf_counter() - started
                rows.append(
                    _result_row(
                        method_id=method_id,
                        method_name=method.name,
                        image=host_path.stem,
                        attack="no_attack",
                        phase="before_attack",
                        host=host,
                        observed=marked,
                        watermark=watermark,
                        extracted=clean,
                        embed_time=embed_time,
                        extract_time=clean_extract_time,
                    )
                )

                if save_outputs:
                    base = output_dir / "images" / method_id / host_path.stem
                    save_image(base / "host_original.png", host)
                    save_image(base / "host_before_attack_watermarked.png", marked)
                    save_image(base / "watermark_extracted_before_attack.png", clean)

                for attack in attacks:
                    if attack.name == "no_attack":
                        continue
                    try:
                        attacked = apply_attack(marked, attack)
                        started = time.perf_counter()
                        extracted = method.extract(attacked, key, host_rgb=host)
                        extract_time = time.perf_counter() - started
                        rows.append(
                            _result_row(
                                method_id=method_id,
                                method_name=method.name,
                                image=host_path.stem,
                                attack=attack.name,
                                phase="after_attack",
                                host=host,
                                observed=attacked,
                                watermark=watermark,
                                extracted=extracted,
                                embed_time=embed_time,
                                extract_time=extract_time,
                            )
                        )
                        if save_outputs:
                            attack_dir = base / "attacks" / attack.name
                            save_image(attack_dir / "host_after_attack.png", attacked)
                            save_image(
                                attack_dir / "watermark_extracted_after_attack.png",
                                extracted,
                            )
                    except Exception as exc:  # continue other attacks/methods
                        failures.append(
                            {
                                "method_id": method_id,
                                "image": host_path.name,
                                "attack": attack.name,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
            except Exception as exc:
                failures.append(
                    {
                        "method_id": method_id,
                        "image": host_path.name,
                        "attack": "embed_or_clean_extract",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    frame, summary, comparison = _write_outputs(rows, failures, output_dir)
    return {
        "results": frame,
        "summary": summary,
        "comparison": comparison,
        "failures": failures,
        "attack_ids": [attack.name for attack in attacks],
        "method_ids": list(methods),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-dir", default="data/host")
    parser.add_argument("--watermark", default="data/watermark/wm.png")
    parser.add_argument("--output", default="results/common_benchmark")
    parser.add_argument("--methods", default="all")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--attack-preset", default="lite")
    parser.add_argument("--no-save-images", action="store_true")
    parser.add_argument("--invert-watermark", action="store_true")
    parser.add_argument("--proposal-step", type=float, default=None)
    # Accepted as compatibility no-ops for older command lines.
    parser.add_argument("--guo-param-mode", default="ignore")
    parser.add_argument("--gaata-param-mode", default="ignore")
    parser.add_argument("--proposal-param-mode", default="ignore")
    args, _unknown = parser.parse_known_args(argv)

    proposal_options = {}
    if args.proposal_step is not None:
        proposal_options["step"] = args.proposal_step

    result = run_benchmark(
        host_dir=args.host_dir,
        watermark_path=args.watermark,
        output_dir=args.output,
        selected_methods=_method_selection(args.methods),
        max_images=args.max_images,
        save_outputs=not args.no_save_images,
        invert_watermark=args.invert_watermark,
        attack_preset=args.attack_preset,
        proposal_options=proposal_options,
    )
    print(
        f"Completed {len(result['results'])} rows for {len(result['method_ids'])} methods; "
        f"failures={len(result['failures'])}."
    )


__all__ = [
    "BASELINE_METHOD_IDS",
    "DEFAULT_METHOD_IDS",
    "run_benchmark",
    "main",
]

if __name__ == "__main__":
    main()
