"""Reproducible MSSCP ablation and safe-set hyperparameter evaluation.

This module is intentionally separated from the deployment adapter.  Research
configurations are fixed before attacks and are evaluated on identical hosts,
attack pixels and journey definitions.  No configuration is selected per host
or per attack.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from watermark_pipeline.evaluation.source_attacks.bridge import (
    apply_source_attack,
    source_attack_suite,
)
from watermark_pipeline.evaluation_policy import access_profile, score_outcome
from watermark_pipeline.realworld.channels import apply_user_scenario
from watermark_pipeline.realworld.scenarios import select_scenarios
from watermark_pipeline.realworld.types import MediaAsset
from watermark_pipeline.shared.io import load_host_rgb, load_watermark_binary
from watermark_pipeline.shared.metrics import ber, nc, ncc, psnr

from .msscp_lpfc import embed_msscp_lpfc, extract_msscp_lpfc


@dataclass(frozen=True)
class ResearchConfiguration:
    config_id: str
    delta: float
    lower_fraction: float
    upper_fraction: float

    @property
    def downward_guard(self) -> float:
        return (0.5 + self.lower_fraction) * self.delta

    @property
    def upward_guard(self) -> float:
        return (0.5 - self.upper_fraction) * self.delta

    @property
    def minimum_guard(self) -> float:
        return min(self.downward_guard, self.upward_guard)

    def to_dict(self) -> dict[str, float | str]:
        data = asdict(self)
        data.update(
            downward_guard=self.downward_guard,
            upward_guard=self.upward_guard,
            minimum_guard=self.minimum_guard,
        )
        return data


PAPER_ABLATIONS: tuple[ResearchConfiguration, ...] = (
    ResearchConfiguration("point_coset_v23_2", 12.59, 0.0, 0.0),
    ResearchConfiguration("guarded_interval_v24", 13.5, 0.0, 0.10),
    ResearchConfiguration("symmetric_safe_set_same_period", 13.5, -0.085, 0.085),
    ResearchConfiguration("msscp_v25", 14.5, -0.085, 0.085),
)


def _bits_from_watermark(watermark: np.ndarray) -> np.ndarray:
    array = np.asarray(watermark)
    threshold = 0.0 if float(np.max(array)) <= 1.0 else 127.0
    return (array.reshape(-1).astype(np.float64) > threshold).astype(np.uint8)


def _watermark_from_bits(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint8).reshape(64, 64) * 255).astype(np.uint8)


def _result_row(
    *,
    config: ResearchConfiguration,
    host_name: str,
    track: str,
    case_id: str,
    watermark: np.ndarray,
    recovered: np.ndarray,
    clean_psnr: float,
    embed_seconds: float,
    extract_seconds: float,
    expected_outcome: str,
) -> dict:
    error = float(ber(watermark, recovered))
    return {
        "method_id": "proposal_msscp",
        "config_id": config.config_id,
        "delta": config.delta,
        "lower_fraction": config.lower_fraction,
        "upper_fraction": config.upper_fraction,
        "downward_guard": config.downward_guard,
        "upward_guard": config.upward_guard,
        "minimum_guard": config.minimum_guard,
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


def evaluate_configurations(
    *,
    root: Path,
    configurations: Sequence[ResearchConfiguration],
    normal_preset: str = "lite",
    host_paths: Sequence[Path] | None = None,
    include_normal_attacks: bool = True,
    include_journeys: bool = True,
) -> tuple[pd.DataFrame, list[dict]]:
    """Evaluate fixed configurations on identical hosts/attacks/journeys."""
    root = Path(root)
    watermark = load_watermark_binary(root / "data" / "watermark" / "wm.png")
    bits = _bits_from_watermark(watermark)
    hosts = list(host_paths) if host_paths is not None else sorted((root / "data" / "host").glob("*.bmp"))
    attacks = source_attack_suite(normal_preset, include_none=False) if include_normal_attacks else []
    scenarios = select_scenarios("all", media_type="image") if include_journeys else []
    rows: list[dict] = []
    failures: list[dict] = []

    for config in configurations:
        for host_path in hosts:
            try:
                host = load_host_rgb(host_path)
                started = time.perf_counter()
                marked, _diagnostics = embed_msscp_lpfc(
                    host,
                    bits,
                    step=config.delta,
                    lower_fraction=config.lower_fraction,
                    upper_fraction=config.upper_fraction,
                    verify_clean=True,
                )
                embed_seconds = time.perf_counter() - started
                clean_psnr = float(psnr(host, marked))
                started = time.perf_counter()
                recovered_bits = extract_msscp_lpfc(marked, step=config.delta)
                extract_seconds = time.perf_counter() - started
                rows.append(_result_row(
                    config=config,
                    host_name=host_path.name,
                    track="clean",
                    case_id="no_attack",
                    watermark=watermark,
                    recovered=_watermark_from_bits(recovered_bits),
                    clean_psnr=clean_psnr,
                    embed_seconds=embed_seconds,
                    extract_seconds=extract_seconds,
                    expected_outcome="recover",
                ))

                for attack in attacks:
                    try:
                        attacked = apply_source_attack(marked, attack)
                        started = time.perf_counter()
                        recovered_bits = extract_msscp_lpfc(attacked, step=config.delta)
                        extract_seconds = time.perf_counter() - started
                        rows.append(_result_row(
                            config=config,
                            host_name=host_path.name,
                            track="normal_attack",
                            case_id=attack.name,
                            watermark=watermark,
                            recovered=_watermark_from_bits(recovered_bits),
                            clean_psnr=clean_psnr,
                            embed_seconds=embed_seconds,
                            extract_seconds=extract_seconds,
                            expected_outcome="recover",
                        ))
                    except Exception as exc:  # pragma: no cover - failure manifest path
                        failures.append({
                            "config_id": config.config_id,
                            "host": host_path.name,
                            "track": "normal_attack",
                            "case_id": attack.name,
                            "error": f"{type(exc).__name__}: {exc}",
                        })

                if scenarios:
                    asset = MediaAsset(
                        asset_id=f"{host_path.stem}__{config.config_id}",
                        media_type="image",
                        units=(marked,),
                        unit_ids=("image",),
                    )
                    for scenario in scenarios:
                        try:
                            received, _trace = apply_user_scenario(asset, scenario)
                            started = time.perf_counter()
                            recovered_bits = extract_msscp_lpfc(received.units[0], step=config.delta)
                            extract_seconds = time.perf_counter() - started
                            rows.append(_result_row(
                                config=config,
                                host_name=host_path.name,
                                track="real_life_journey",
                                case_id=scenario.scenario_id,
                                watermark=watermark,
                                recovered=_watermark_from_bits(recovered_bits),
                                clean_psnr=clean_psnr,
                                embed_seconds=embed_seconds,
                                extract_seconds=extract_seconds,
                                expected_outcome=scenario.expected_outcome,
                            ))
                        except Exception as exc:  # pragma: no cover
                            failures.append({
                                "config_id": config.config_id,
                                "host": host_path.name,
                                "track": "real_life_journey",
                                "case_id": scenario.scenario_id,
                                "error": f"{type(exc).__name__}: {exc}",
                            })
            except Exception as exc:
                failures.append({
                    "config_id": config.config_id,
                    "host": host_path.name,
                    "track": "embed_or_clean",
                    "case_id": "embed_or_clean",
                    "error": f"{type(exc).__name__}: {exc}",
                })
    return pd.DataFrame(rows), failures


def summarize_results(
    per_case: pd.DataFrame,
    *,
    minimum_psnr: float = 50.0,
    require_clean_exact: bool = True,
    expected_host_count: int | None = None,
) -> pd.DataFrame:
    if per_case.empty:
        return pd.DataFrame()
    records: list[dict] = []
    for config_id, frame in per_case.groupby("config_id", sort=False):
        clean = frame[frame.track == "clean"]
        normal = frame[frame.track == "normal_attack"]
        journeys = frame[frame.track == "real_life_journey"]
        attacked = frame[frame.track != "clean"]
        clean_exact = bool((clean.ber == 0.0).all()) and not clean.empty
        minimum = float(clean.clean_psnr.min()) if not clean.empty else float("nan")
        host_count = int(frame.host_case.nunique())
        complete = expected_host_count is None or host_count == int(expected_host_count)
        feasible = bool(
            complete
            and (not require_clean_exact or clean_exact)
            and np.isfinite(minimum)
            and minimum >= float(minimum_psnr)
        )
        first = frame.iloc[0]
        records.append({
            "config_id": config_id,
            "delta": float(first.delta),
            "lower_fraction": float(first.lower_fraction),
            "upper_fraction": float(first.upper_fraction),
            "minimum_guard": float(first.minimum_guard),
            "host_count": host_count,
            "complete_host_coverage": complete,
            "clean_exact": clean_exact,
            "clean_psnr_mean": float(clean.clean_psnr.mean()),
            "clean_psnr_min": minimum,
            "normal_ber_mean": float(normal.ber.mean()) if not normal.empty else float("nan"),
            "normal_pass_rate": float(normal.outcome_pass.mean()) if not normal.empty else float("nan"),
            "journey_ber_mean": float(journeys.ber.mean()) if not journeys.empty else float("nan"),
            "journey_pass_rate": float(journeys.outcome_pass.mean()) if not journeys.empty else float("nan"),
            "combined_attacked_ber": float(attacked.ber.mean()) if not attacked.empty else float("nan"),
            "feasible": feasible,
        })
    summary = pd.DataFrame(records)
    summary["selection_rank"] = np.nan
    feasible_frame = summary[summary.feasible]
    if feasible_frame["combined_attacked_ber"].notna().any():
        feasible = feasible_frame.sort_values(
            ["combined_attacked_ber", "journey_ber_mean", "normal_ber_mean", "clean_psnr_mean"],
            ascending=[True, True, True, False],
        )
    else:
        feasible = feasible_frame.sort_values(
            ["clean_psnr_mean", "minimum_guard"], ascending=[False, False]
        )
    summary.loc[feasible.index, "selection_rank"] = np.arange(1, len(feasible) + 1)
    return summary.sort_values(["feasible", "selection_rank", "config_id"], ascending=[False, True, True])


def parse_float_list(text: str) -> list[float]:
    values = [float(part.strip()) for part in str(text).split(",") if part.strip()]
    if not values:
        raise ValueError("expected at least one comma-separated numeric value")
    return values


def build_symmetric_grid(deltas: Iterable[float], half_widths: Iterable[float]) -> list[ResearchConfiguration]:
    configs: list[ResearchConfiguration] = []
    for delta in deltas:
        for width in half_widths:
            if width < 0.0 or width > 0.5:
                raise ValueError("safe-set half-width must be in [0, 0.5]")
            configs.append(ResearchConfiguration(
                config_id=f"d{float(delta):.6g}_h{float(width):.6g}",
                delta=float(delta),
                lower_fraction=-float(width),
                upper_fraction=float(width),
            ))
    return configs


__all__ = [
    "ResearchConfiguration",
    "PAPER_ABLATIONS",
    "evaluate_configurations",
    "summarize_results",
    "parse_float_list",
    "build_symmetric_grid",
]
