"""Common access labels and explicit recovery/detection screening policy."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .revision.proposal import L as PAYLOAD_BITS

RECOVERY_BER_THRESHOLD = 0.10
DETECTION_NULL_ACCURACY = 0.50
DETECTION_NULL_STD = math.sqrt(0.25 / PAYLOAD_BITS)
DETECTION_Z_THRESHOLD = 5.0

# These labels describe information available at extraction. They prevent a
# host-assisted or embedding-reference baseline from being reported as if it
# had the same access contract as the blind proposal.
METHOD_ACCESS: dict[str, dict[str, Any]] = {
    "proposal_msscp": {
        "method_family": "proposal",
        "access_class": "blind_public_parameters",
        "is_blind": True,
        "uses_original_host": False,
        "uses_original_watermark_components": False,
    },
    "guo2017_dwt_qr_fa": {
        "method_family": "baseline",
        "access_class": "blind_secret_key",
        "is_blind": True,
        "uses_original_host": False,
        "uses_original_watermark_components": False,
    },
    "hess_nha2023": {
        "method_family": "baseline",
        "access_class": "blind_algorithm_key",
        "is_blind": True,
        "uses_original_host": False,
        "uses_original_watermark_components": False,
    },
    "qwt_qsvd_zhang2022_blind": {
        "method_family": "baseline",
        "access_class": "blind_algorithm_key",
        "is_blind": True,
        "uses_original_host": False,
        "uses_original_watermark_components": False,
    },
    "zhu2021_iwt_svd_adapted": {
        "method_family": "baseline",
        "access_class": "blind_algorithm_key",
        "is_blind": True,
        "uses_original_host": False,
        "uses_original_watermark_components": False,
    },
    "dwt_hd_svd_2025": {
        "method_family": "baseline",
        "access_class": "semi_blind_embedding_reference",
        "is_blind": False,
        "uses_original_host": False,
        "uses_original_watermark_components": True,
    },
    "gaata2022_dwt_hess_fwa": {
        "method_family": "baseline",
        "access_class": "semi_blind_embedding_metadata",
        "is_blind": False,
        "uses_original_host": False,
        "uses_original_watermark_components": False,
    },
    "qwt_qsvd_zhang2022_semiblind": {
        "method_family": "baseline",
        "access_class": "semi_blind_reference_singular_values",
        "is_blind": False,
        "uses_original_host": False,
        "uses_original_watermark_components": False,
    },
    "kumar2021": {
        "method_family": "baseline",
        "access_class": "non_blind_host_and_watermark_sidebands",
        "is_blind": False,
        "uses_original_host": True,
        "uses_original_watermark_components": True,
    },
    "roy2018_dwt_svd": {
        "method_family": "baseline",
        "access_class": "non_blind_original_host",
        "is_blind": False,
        "uses_original_host": True,
        "uses_original_watermark_components": False,
    },
    "dwt_wht_svd_2024": {
        "method_family": "baseline",
        "access_class": "non_blind_original_host",
        "is_blind": False,
        "uses_original_host": True,
        "uses_original_watermark_components": False,
    },
}


def access_profile(method_id: str) -> dict[str, Any]:
    try:
        return dict(METHOD_ACCESS[str(method_id)])
    except KeyError as exc:
        raise KeyError(f"Missing extraction-access profile for {method_id!r}") from exc


def _expected_outcome(track: str, supplied: Any) -> str:
    if isinstance(supplied, str) and supplied.strip():
        return supplied.strip().lower()
    if track in {"clean", "normal_attack"}:
        return "recover"
    return "detect"


def score_outcome(*, ber: float, track: str, expected_outcome: Any) -> dict[str, Any]:
    bit_accuracy = 1.0 - float(ber)
    detection_z = (bit_accuracy - DETECTION_NULL_ACCURACY) / DETECTION_NULL_STD
    expected = _expected_outcome(str(track), expected_outcome)
    recovery_limit = 0.0 if str(track) == "clean" else RECOVERY_BER_THRESHOLD
    recovery_pass = float(ber) <= recovery_limit + 1e-15
    detection_pass = detection_z >= DETECTION_Z_THRESHOLD
    if expected == "recover":
        outcome_pass = recovery_pass
    elif expected == "detect":
        outcome_pass = detection_pass
    elif expected == "reject":
        outcome_pass = not detection_pass
    else:
        raise ValueError(f"Unknown expected outcome: {expected!r}")
    return {
        "expected_outcome": expected,
        "recovery_ber_threshold": recovery_limit,
        "detection_null_accuracy": DETECTION_NULL_ACCURACY,
        "detection_z": float(detection_z),
        "detection_z_threshold": DETECTION_Z_THRESHOLD,
        "recovery_pass": bool(recovery_pass),
        "detection_pass": bool(detection_pass),
        "outcome_pass": bool(outcome_pass),
        "outcome_policy_note": (
            "Detection is a 5-sigma screening rule against an independent "
            "4096-bit fair-null model; it is not a replacement for empirical "
            "wrong-key calibration."
        ),
    }


def enrich_result_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Add access and outcome fields to an existing per-case result table."""
    if frame.empty:
        return frame.copy()
    rows: list[dict[str, Any]] = []
    for row in frame.to_dict(orient="records"):
        method_id = str(row["method_id"])
        supplied = row.get("expected_outcome")
        if supplied is None or (isinstance(supplied, float) and np.isnan(supplied)):
            supplied = None
        row.update(access_profile(method_id))
        row.update(
            score_outcome(
                ber=float(row["ber"]),
                track=str(row["track"]),
                expected_outcome=supplied,
            )
        )
        row["operational_pass"] = True
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_results(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    return (
        frame.groupby(
            [
                "method_id",
                "method_name",
                "method_family",
                "access_class",
                "is_blind",
                "track",
            ],
            dropna=False,
        )
        .agg(
            cases=("case_id", "count"),
            operational_pass_rate=("operational_pass", "mean"),
            outcome_pass_rate=("outcome_pass", "mean"),
            psnr_mean=("psnr", "mean"),
            ssim_mean=("ssim", "mean"),
            nc_mean=("nc", "mean"),
            ncc_mean=("ncc", "mean"),
            ber_mean=("ber", "mean"),
            bit_accuracy_mean=("bit_accuracy", "mean"),
            detection_z_mean=("detection_z", "mean"),
            extract_seconds_mean=("extract_seconds", "mean"),
        )
        .reset_index()
    )


__all__ = [
    "RECOVERY_BER_THRESHOLD",
    "DETECTION_NULL_ACCURACY",
    "DETECTION_NULL_STD",
    "DETECTION_Z_THRESHOLD",
    "METHOD_ACCESS",
    "access_profile",
    "score_outcome",
    "enrich_result_frame",
    "summarize_results",
]
