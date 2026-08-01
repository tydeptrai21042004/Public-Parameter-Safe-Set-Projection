"""Publication-oriented validation for the V25 maximal safe-set canonical operator."""
from __future__ import annotations

from dataclasses import asdict
import json
import shutil
import subprocess
import tempfile
import zlib
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import pandas as pd

from watermark_pipeline.shared.io import load_rgb
from watermark_pipeline.realworld.channels import apply_user_scenario
from watermark_pipeline.realworld.scenarios import select_scenarios
from watermark_pipeline.realworld.types import MediaAsset

from .adapters import (
    AUDIO_CARRIER_SAMPLES,
    AUDIO_DEFAULT_SAMPLE_RATE,
    AudioSpectralAdapter,
    BinaryDifferenceAdapter,
    ImageLPFCAdapter,
    VideoSpatiotemporalAdapter,
)
from .canonical import DEFAULT_PROFILE, build_conformance_manifest
from .evaluation_policy import score_outcome
from .journeys import (
    JourneyTemplate,
    apply_typed_journey,
    build_pilot_severity_map,
    journey_interaction,
    select_journeys,
)
from .media import embed_unified_media, extract_unified_media
from .payloads import PAYLOAD_BITS, payload_to_bits

# Compatibility export.  V25 uses a fixed canonical profile; the corresponding
# raw video magnitude scale is 76.0.
VIDEO_ROBUST_STEP = DEFAULT_PROFILE.video_native_cell


def _ber(expected: np.ndarray, recovered: np.ndarray) -> float:
    return float(
        np.mean(
            np.asarray(expected, dtype=np.uint8).reshape(-1)
            != np.asarray(recovered, dtype=np.uint8).reshape(-1)
        )
    )


def _format_valid(media: Any, media_type: str, reference: Any) -> bool:
    value = np.asarray(media)
    ref = np.asarray(reference)
    if value.shape != ref.shape:
        return False
    if media_type in {"image", "video"}:
        return value.dtype == np.uint8 and bool(np.all((value >= 0) & (value <= 255)))
    if media_type == "audio":
        return value.dtype == np.int16
    if media_type == "binary":
        return value.dtype == np.uint8
    return False


def _result_row(
    *,
    media_type: str,
    host_case: str,
    track: str,
    case_id: str,
    expected: np.ndarray,
    recovered: np.ndarray,
    expected_outcome: str,
    format_validity_pass: bool,
    quality: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    error = _ber(expected, recovered)
    row = {
        "method_id": "proposal_msscp",
        "media_type": media_type,
        "host_case": host_case,
        "track": track,
        "case_id": case_id,
        "ber": error,
        "bit_accuracy": 1.0 - error,
        "format_validity_pass": bool(format_validity_pass),
        "operational_pass": True,
        **score_outcome(ber=error, track=track, expected_outcome=expected_outcome),
    }
    row.update(quality or {})
    row.update(metadata or {})
    return row


def _synthetic_audio(case_id: str, *, sample_rate: int = AUDIO_DEFAULT_SAMPLE_RATE) -> np.ndarray:
    count = AUDIO_CARRIER_SAMPLES + 4096
    t = np.arange(count, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(zlib.crc32(case_id.encode("utf-8")))
    if case_id == "multitone":
        signal = (
            0.30 * np.sin(2 * np.pi * 220 * t)
            + 0.18 * np.sin(2 * np.pi * 440 * t)
            + 0.12 * np.sin(2 * np.pi * 997 * t)
            + 0.07 * np.sin(2 * np.pi * 2777 * t)
            + 0.035 * rng.standard_normal(count)
        )
    elif case_id == "chirp_mix":
        phase = 2 * np.pi * (180 * t + 0.5 * 1600 / max(t[-1], 1e-9) * t * t)
        signal = 0.34 * np.sin(phase) + 0.12 * np.sin(2 * np.pi * 330 * t) + 0.04 * rng.standard_normal(count)
    elif case_id == "am_noise":
        envelope = 0.35 + 0.25 * np.sin(2 * np.pi * 2.7 * t) ** 2
        carrier = 0.45 * np.sin(2 * np.pi * 180 * t) + 0.20 * np.sin(2 * np.pi * 720 * t) + 0.12 * rng.standard_normal(count)
        signal = envelope * carrier
    else:
        raise KeyError(case_id)
    return np.clip(np.rint(signal * 32767), -32768, 32767).astype(np.int16)


def _video_host(image: np.ndarray, *, frames: int = 7) -> np.ndarray:
    if frames < 4:
        raise ValueError("the spatiotemporal adapter needs at least four frames")
    return np.stack(
        [
            np.roll(
                np.roll(image, shift=index - frames // 2, axis=1),
                shift=(index % 3) - 1,
                axis=0,
            )
            for index in range(frames)
        ],
        axis=0,
    )


def _h264_roundtrip(frames: np.ndarray, *, crf: int, fps: int = 7) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for H.264 validation")
    with tempfile.TemporaryDirectory(prefix="wm_video_h264_") as temp_dir:
        temp = Path(temp_dir)
        source_dir = temp / "source"
        decoded_dir = temp / "decoded"
        source_dir.mkdir()
        decoded_dir.mkdir()
        for index, frame in enumerate(np.asarray(frames, dtype=np.uint8)):
            cv2.imwrite(
                str(source_dir / f"frame_{index:04d}.png"),
                cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
            )
        encoded = temp / "encoded.mp4"
        subprocess.run(
            [
                ffmpeg,
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(source_dir / "frame_%04d.png"),
                "-c:v",
                "libx264",
                "-crf",
                str(int(crf)),
                "-pix_fmt",
                "yuv420p",
                str(encoded),
            ],
            check=True,
        )
        subprocess.run(
            [
                ffmpeg,
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(encoded),
                str(decoded_dir / "frame_%04d.png"),
            ],
            check=True,
        )
        decoded_files = sorted(decoded_dir.glob("frame_*.png"))
        decoded = [
            cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            for path in decoded_files
        ]
    if len(decoded) < len(frames):
        raise RuntimeError("H.264 round trip returned fewer frames than expected")
    return np.stack(decoded[: len(frames)], axis=0).astype(np.uint8)


def _single_operation_journey(parent: JourneyTemplate, position: int) -> JourneyTemplate:
    operation = parent.operations[position]
    return JourneyTemplate(
        journey_id=f"{parent.journey_id}__stage_{position}",
        display_name=f"{parent.display_name}: stage {position}",
        operations=(operation,),
        expected_outcome=parent.expected_outcome,
        description="Isolated stage used for journey-interaction measurement.",
    )


def _typed_journey_rows(
    *,
    media_type: str,
    host_case: str,
    carrier: Any,
    marked: Any,
    bits: np.ndarray,
    quality: dict[str, Any],
    journeys: tuple[JourneyTemplate, ...],
    severity_map: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    interactions: list[dict[str, Any]] = []
    for journey in journeys:
        execution = apply_typed_journey(
            marked, media_type=media_type, journey=journey, severity_map=severity_map
        )
        recovered = extract_unified_media(execution.output, media_type=media_type)
        full_ber = _ber(bits, recovered)
        rows.append(
            _result_row(
                media_type=media_type,
                host_case=host_case,
                track="canonical_journey",
                case_id=journey.journey_id,
                expected=bits,
                recovered=recovered,
                expected_outcome=journey.expected_outcome,
                format_validity_pass=_format_valid(execution.output, media_type, carrier),
                metadata={
                    "journey_trace": json.dumps([asdict(step) for step in execution.trace], default=str, sort_keys=True),
                    "journey_semantics": "shared typed template with medium-specific realizations",
                },
            )
        )
        if len(journey.operations) > 1:
            stage_bers = []
            for position in range(len(journey.operations)):
                isolated = apply_typed_journey(
                    marked,
                    media_type=media_type,
                    journey=_single_operation_journey(journey, position),
                    severity_map=severity_map,
                )
                stage_recovered = extract_unified_media(isolated.output, media_type=media_type)
                stage_bers.append(_ber(bits, stage_recovered))
            interactions.append(
                {
                    "media_type": media_type,
                    "host_case": host_case,
                    "journey_id": journey.journey_id,
                    "full_ber": full_ber,
                    "maximum_isolated_stage_ber": float(max(stage_bers)),
                    "journey_interaction": journey_interaction(full_ber, stage_bers),
                    "isolated_stage_bers": json.dumps(stage_bers),
                }
            )
    return rows, interactions


def _controlled_binary_flip(marked: np.ndarray, indices: np.ndarray) -> np.ndarray:
    output = np.asarray(marked, dtype=np.uint8).copy()
    pairs = output[: 2 * PAYLOAD_BITS].reshape(PAYLOAD_BITS, 2)
    for index in indices:
        if pairs[index, 0] <= 255 - int(DEFAULT_PROFILE.binary_native_cell):
            pairs[index, 0] += np.uint8(int(DEFAULT_PROFILE.binary_native_cell))
        else:
            pairs[index, 0] -= np.uint8(int(DEFAULT_PROFILE.binary_native_cell))
    return output


def run_multimedia_validation(
    *,
    root: str | Path,
    output_dir: str | Path,
    image_hosts: Iterable[str] = ("airplane.bmp", "sailboat.bmp", "baboon.bmp"),
    video_hosts: Iterable[str] = ("airplane.bmp", "sailboat.bmp", "baboon.bmp"),
    audio_cases: Iterable[str] = ("multitone", "chirp_mix", "am_noise"),
) -> dict[str, Any]:
    root = Path(root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    watermark = cv2.imread(str(root / "data" / "watermark" / "wm.png"), cv2.IMREAD_GRAYSCALE)
    if watermark is None:
        raise FileNotFoundError("missing watermark image")
    bits = payload_to_bits(watermark, payload_type="image")
    journeys = select_journeys("all")
    calibration_image = load_rgb(root / "data" / "host" / "airplane.bmp")
    calibration_image = cv2.resize(calibration_image, (128, 128), interpolation=cv2.INTER_AREA)
    calibration_audio = _synthetic_audio("multitone")[:48_000]
    calibration_binary = np.random.default_rng(771).integers(0, 256, 8192, dtype=np.uint8)
    severity_map = build_pilot_severity_map(
        {
            "image": calibration_image,
            "video": np.stack([np.roll(calibration_image, index, axis=1) for index in range(4)]),
            "audio": calibration_audio,
            "binary": calibration_binary,
        },
        journeys,
    )
    rows: list[dict[str, Any]] = []
    interactions: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    conformance = build_conformance_manifest(
        [
            ImageLPFCAdapter.declaration,
            VideoSpatiotemporalAdapter.declaration,
            AudioSpectralAdapter.declaration,
            BinaryDifferenceAdapter.declaration,
        ]
    )

    for host_name in image_hosts:
        carrier = load_rgb(root / "data" / "host" / host_name)
        try:
            embedded = embed_unified_media(carrier, bits, media_type="image", payload_type="bits")
            clean = extract_unified_media(embedded.marked_media, media_type="image")
            rows.append(
                _result_row(
                    media_type="image",
                    host_case=host_name,
                    track="clean",
                    case_id="no_attack",
                    expected=bits,
                    recovered=clean,
                    expected_outcome="recover",
                    format_validity_pass=_format_valid(embedded.marked_media, "image", carrier),
                    quality=embedded.quality,
                    metadata={"core_operator_sha256": embedded.adapter_metadata["core_operator_sha256"]},
                )
            )
            new_rows, new_interactions = _typed_journey_rows(
                media_type="image",
                host_case=host_name,
                carrier=carrier,
                marked=embedded.marked_media,
                bits=bits,
                quality=embedded.quality,
                journeys=journeys,
                severity_map=severity_map,
            )
            rows.extend(new_rows)
            interactions.extend(new_interactions)
        except Exception as exc:
            failures.append({"media_type": "image", "host_case": host_name, "case_id": "embed_or_journey", "error": f"{type(exc).__name__}: {exc}"})

    for host_name in video_hosts:
        image = load_rgb(root / "data" / "host" / host_name)
        carrier = _video_host(image)
        try:
            embedded = embed_unified_media(carrier, bits, media_type="video", payload_type="bits")
            clean = extract_unified_media(embedded.marked_media, media_type="video")
            rows.append(
                _result_row(
                    media_type="video",
                    host_case=host_name,
                    track="clean",
                    case_id="no_attack",
                    expected=bits,
                    recovered=clean,
                    expected_outcome="recover",
                    format_validity_pass=_format_valid(embedded.marked_media, "video", carrier),
                    quality=embedded.quality,
                    metadata={"core_operator_sha256": embedded.adapter_metadata["core_operator_sha256"]},
                )
            )
            new_rows, new_interactions = _typed_journey_rows(
                media_type="video",
                host_case=host_name,
                carrier=carrier,
                marked=embedded.marked_media,
                bits=bits,
                quality=embedded.quality,
                journeys=journeys,
                severity_map=severity_map,
            )
            rows.extend(new_rows)
            interactions.extend(new_interactions)
            for crf in (23, 30):
                received = _h264_roundtrip(embedded.marked_media, crf=crf)
                recovered = extract_unified_media(received, media_type="video")
                rows.append(
                    _result_row(
                        media_type="video",
                        host_case=host_name,
                        track="codec_attack",
                        case_id=f"h264_crf{crf}",
                        expected=bits,
                        recovered=recovered,
                        expected_outcome="detect",
                        format_validity_pass=_format_valid(received, "video", carrier),
                        metadata={"codec": "H.264/libx264 yuv420p", "crf": crf},
                    )
                )
        except Exception as exc:
            failures.append({"media_type": "video", "host_case": host_name, "case_id": "embed_or_journey", "error": f"{type(exc).__name__}: {exc}"})

    legacy_audio_scenarios = select_scenarios("all", media_type="audio")
    for case_id in audio_cases:
        carrier = _synthetic_audio(case_id)
        try:
            embedded = embed_unified_media(carrier, bits, media_type="audio", payload_type="bits")
            clean = extract_unified_media(embedded.marked_media, media_type="audio")
            rows.append(
                _result_row(
                    media_type="audio",
                    host_case=case_id,
                    track="clean",
                    case_id="no_attack",
                    expected=bits,
                    recovered=clean,
                    expected_outcome="recover",
                    format_validity_pass=_format_valid(embedded.marked_media, "audio", carrier),
                    quality=embedded.quality,
                    metadata={"core_operator_sha256": embedded.adapter_metadata["core_operator_sha256"]},
                )
            )
            new_rows, new_interactions = _typed_journey_rows(
                media_type="audio",
                host_case=case_id,
                carrier=carrier,
                marked=embedded.marked_media,
                bits=bits,
                quality=embedded.quality,
                journeys=journeys,
                severity_map=severity_map,
            )
            rows.extend(new_rows)
            interactions.extend(new_interactions)
            asset = MediaAsset(asset_id=f"audio__{case_id}", media_type="audio", units=(embedded.marked_media,), unit_ids=("pcm",))
            for scenario in legacy_audio_scenarios:
                received, trace = apply_user_scenario(asset, scenario)
                recovered = extract_unified_media(received.units[0], media_type="audio")
                rows.append(
                    _result_row(
                        media_type="audio",
                        host_case=case_id,
                        track="established_journey",
                        case_id=scenario.scenario_id,
                        expected=bits,
                        recovered=recovered,
                        expected_outcome=scenario.expected_outcome,
                        format_validity_pass=_format_valid(received.units[0], "audio", carrier),
                        metadata={"journey_trace": json.dumps(trace, sort_keys=True)},
                    )
                )
        except Exception as exc:
            failures.append({"media_type": "audio", "host_case": case_id, "case_id": "embed_or_journey", "error": f"{type(exc).__name__}: {exc}"})

    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        carrier = rng.integers(0, 256, 16_384, dtype=np.uint8)
        host_case = f"seed_{seed}"
        try:
            embedded = embed_unified_media(carrier, bits, media_type="binary", payload_type="bits")
            clean = extract_unified_media(embedded.marked_media, media_type="binary")
            rows.append(
                _result_row(
                    media_type="binary",
                    host_case=host_case,
                    track="clean",
                    case_id="no_attack",
                    expected=bits,
                    recovered=clean,
                    expected_outcome="recover",
                    format_validity_pass=_format_valid(embedded.marked_media, "binary", carrier),
                    quality=embedded.quality,
                    metadata={"core_operator_sha256": embedded.adapter_metadata["core_operator_sha256"]},
                )
            )
            new_rows, new_interactions = _typed_journey_rows(
                media_type="binary",
                host_case=host_case,
                carrier=carrier,
                marked=embedded.marked_media,
                bits=bits,
                quality=embedded.quality,
                journeys=journeys,
                severity_map=severity_map,
            )
            rows.extend(new_rows)
            interactions.extend(new_interactions)
            for rate in (0.001, 0.01):
                count = max(1, int(round(PAYLOAD_BITS * rate)))
                indices = rng.choice(PAYLOAD_BITS, size=count, replace=False)
                corrupted = _controlled_binary_flip(embedded.marked_media, indices)
                recovered = extract_unified_media(corrupted, media_type="binary")
                rows.append(
                    _result_row(
                        media_type="binary",
                        host_case=host_case,
                        track="bounded_corruption",
                        case_id=f"coordinate_flip_rate_{rate:g}",
                        expected=bits,
                        recovered=recovered,
                        expected_outcome="recover",
                        format_validity_pass=_format_valid(corrupted, "binary", carrier),
                        metadata={"coordinate_flip_count": count, "corruption_rate": rate},
                    )
                )
        except Exception as exc:
            failures.append({"media_type": "binary", "host_case": host_case, "case_id": "embed_or_journey", "error": f"{type(exc).__name__}: {exc}"})

    reference_image = load_rgb(root / "data" / "host" / "airplane.bmp")
    payload_examples = {
        "audio_payload_fingerprint": (_synthetic_audio("multitone")[:48_000], "audio"),
        "video_payload_fingerprint": (_video_host(reference_image, frames=4), "video"),
        "byte_payload_fingerprint": (np.arange(10_000, dtype=np.uint16), "bytes"),
    }
    for case_id, (payload, payload_type) in payload_examples.items():
        expected = payload_to_bits(payload, payload_type=payload_type)
        embedded = embed_unified_media(reference_image, payload, media_type="image", payload_type=payload_type)
        recovered = extract_unified_media(embedded.marked_media, media_type="image")
        rows.append(
            _result_row(
                media_type="payload_fingerprint",
                host_case="airplane.bmp",
                track="payload_fingerprint",
                case_id=case_id,
                expected=expected,
                recovered=recovered,
                expected_outcome="recover",
                format_validity_pass=True,
                quality=embedded.quality,
                metadata={"payload_semantics": "4096-bit SHAKE256 identity fingerprint; source object is not reconstructed"},
            )
        )

    frame = pd.DataFrame(rows)
    summary = (
        frame.groupby(["media_type", "track"], dropna=False)
        .agg(
            cases=("case_id", "count"),
            operational_pass_rate=("operational_pass", "mean"),
            format_validity_rate=("format_validity_pass", "mean"),
            ber_mean=("ber", "mean"),
            ber_max=("ber", "max"),
            bit_accuracy_mean=("bit_accuracy", "mean"),
            outcome_pass_rate=("outcome_pass", "mean"),
        )
        .reset_index()
    )
    interaction_frame = pd.DataFrame(interactions)
    frame.to_csv(output / "multimedia_per_case_results.csv", index=False)
    summary.to_csv(output / "multimedia_summary.csv", index=False)
    interaction_frame.to_csv(output / "journey_interaction_results.csv", index=False)
    (output / "canonical_conformance.json").write_text(json.dumps(conformance, indent=2), encoding="utf-8")
    (output / "severity_calibration.json").write_text(
        json.dumps(severity_map, indent=2), encoding="utf-8"
    )

    manifest = {
        "schema_version": 3,
        "framework_id": "msscp_journey_v25",
        "method_id": "proposal_msscp",
        "profile": DEFAULT_PROFILE.to_dict(),
        "conformance": conformance,
        "severity_calibration": {
            "file": "severity_calibration.json",
            "quality_loss": severity_map["quality_loss"],
            "semantic_target_law": severity_map["semantic_target_law"],
            "scope": "pilot calibration on bundled representative carriers; rebuild on a declared development corpus for publication",
        },
        "typed_journey_ids": [journey.journey_id for journey in journeys],
        "row_count": int(len(frame)),
        "interaction_row_count": int(len(interaction_frame)),
        "failures": failures,
        "claims": {
            "same_raw_transform": False,
            "same_canonical_projection_and_decoder": True,
            "same_payload_space": True,
            "same_journey_grammar": True,
            "medium_specific_analysis_synthesis": True,
            "arbitrary_file_robustness": False,
        },
    }
    (output / "multimedia_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"results": frame, "summary": summary, "interactions": interaction_frame, "manifest": manifest}


__all__ = [
    "VIDEO_ROBUST_STEP",
    "_synthetic_audio",
    "_video_host",
    "_h264_roundtrip",
    "run_multimedia_validation",
    "main",
]


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("results/multimedia_v25"))
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    result = run_multimedia_validation(root=root, output_dir=output)
    print(result["summary"].to_string(index=False))
    print(f"failures={len(result['manifest']['failures'])}")


if __name__ == "__main__":
    main()
