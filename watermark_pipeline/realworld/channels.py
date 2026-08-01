from __future__ import annotations

from typing import Any, Callable

import numpy as np

from watermark_pipeline.shared.attacks import AttackConfig, apply_attack

from .types import MediaAsset, UserScenario

_ChannelFunction = Callable[[np.ndarray, dict[str, Any]], np.ndarray]
_CHANNELS: dict[tuple[str, str], _ChannelFunction] = {}


def register_channel_operation(media_type: str, operation: str, function: _ChannelFunction) -> None:
    key = (str(media_type).strip().lower(), str(operation).strip().lower())
    if key in _CHANNELS:
        raise ValueError(f"Channel operation already registered: {key}")
    _CHANNELS[key] = function


def _raster_operation(operation: str) -> _ChannelFunction:
    def run(unit: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        return apply_attack(
            unit,
            AttackConfig(
                attack_id=f"journey__{operation}",
                group=operation,
                params=dict(params),
                category="real_world_journey",
                severity="scenario",
            ),
        )
    return run



def _pcm16(unit: np.ndarray) -> np.ndarray:
    audio = np.asarray(unit)
    if audio.ndim != 1 or audio.dtype != np.int16:
        raise ValueError("Audio journey units must be mono int16 PCM arrays")
    return audio


def _audio_none(unit: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    del params
    return _pcm16(unit).copy()


def _audio_gain(unit: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    audio = _pcm16(unit).astype(np.float64)
    factor = float(params.get("factor", 1.0))
    return np.clip(np.rint(audio * factor), -32768, 32767).astype(np.int16)


def _audio_awgn(unit: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    audio_i16 = _pcm16(unit)
    audio = audio_i16.astype(np.float64)
    snr_db = float(params.get("snr_db", 30.0))
    seed = int(params.get("seed", 123))
    signal_power = float(np.mean(audio * audio))
    if signal_power <= 0.0:
        return audio_i16.copy()
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape)
    return np.clip(np.rint(audio + noise), -32768, 32767).astype(np.int16)


def _audio_lowpass(unit: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    audio_i16 = _pcm16(unit)
    sample_rate = int(params.get("sample_rate", 48_000))
    cutoff_hz = float(params.get("cutoff_hz", 10_000.0))
    order = int(params.get("order", 6))
    cutoff_hz = min(cutoff_hz, 0.49 * sample_rate)
    sos = butter(order, cutoff_hz, btype="low", fs=sample_rate, output="sos")
    filtered = sosfilt(sos, audio_i16.astype(np.float64))
    return np.clip(np.rint(filtered), -32768, 32767).astype(np.int16)


def _audio_resample_roundtrip(unit: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    from math import gcd
    from scipy.signal import resample_poly

    audio_i16 = _pcm16(unit)
    source_rate = int(params.get("source_rate", 48_000))
    intermediate_rate = int(params.get("intermediate_rate", 44_100))
    divisor = gcd(source_rate, intermediate_rate)
    down = resample_poly(
        audio_i16.astype(np.float64),
        intermediate_rate // divisor,
        source_rate // divisor,
    )
    up = resample_poly(
        down,
        source_rate // divisor,
        intermediate_rate // divisor,
    )
    if up.size < audio_i16.size:
        up = np.pad(up, (0, audio_i16.size - up.size))
    return np.clip(np.rint(up[: audio_i16.size]), -32768, 32767).astype(np.int16)


def _audio_mp3_roundtrip(unit: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path
    from scipy.io import wavfile

    audio_i16 = _pcm16(unit)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for the MP3 journey")
    sample_rate = int(params.get("sample_rate", 48_000))
    bitrate = str(params.get("bitrate", "128k"))
    with tempfile.TemporaryDirectory(prefix="wm_audio_mp3_") as temp_dir:
        temp = Path(temp_dir)
        source = temp / "source.wav"
        encoded = temp / "encoded.mp3"
        decoded = temp / "decoded.wav"
        wavfile.write(source, sample_rate, audio_i16)
        subprocess.run(
            [ffmpeg, "-loglevel", "error", "-y", "-i", str(source), "-b:a", bitrate, str(encoded)],
            check=True,
        )
        subprocess.run(
            [ffmpeg, "-loglevel", "error", "-y", "-i", str(encoded), "-ac", "1", "-ar", str(sample_rate), str(decoded)],
            check=True,
        )
        decoded_rate, decoded_audio = wavfile.read(decoded)
    if int(decoded_rate) != sample_rate:
        raise RuntimeError("Unexpected MP3 decoder sample rate")
    decoded_audio = np.asarray(decoded_audio)
    if decoded_audio.ndim == 2:
        decoded_audio = np.rint(decoded_audio.astype(np.float64).mean(axis=1)).astype(np.int16)
    decoded_audio = decoded_audio.astype(np.int16, copy=False)
    if decoded_audio.size < audio_i16.size:
        decoded_audio = np.pad(decoded_audio, (0, audio_i16.size - decoded_audio.size))
    return decoded_audio[: audio_i16.size].copy()


for _operation, _function in {
    "none": _audio_none,
    "gain": _audio_gain,
    "awgn": _audio_awgn,
    "lowpass": _audio_lowpass,
    "resample_roundtrip": _audio_resample_roundtrip,
    "mp3_roundtrip": _audio_mp3_roundtrip,
}.items():
    _CHANNELS[("audio", _operation)] = _function


def _resolve(media_type: str, operation: str) -> _ChannelFunction:
    exact = (media_type, operation)
    generic = ("raster", operation)
    if exact in _CHANNELS:
        return _CHANNELS[exact]
    if media_type in {"image", "document_pages", "video_frames"}:
        return _CHANNELS.setdefault(generic, _raster_operation(operation))
    raise KeyError(
        f"No channel operation '{operation}' for media type '{media_type}'. "
        "Register it with realworld.channels.register_channel_operation."
    )


def apply_user_scenario(asset: MediaAsset, scenario: UserScenario) -> tuple[MediaAsset, list[dict[str, Any]]]:
    if asset.media_type not in scenario.supported_media:
        raise ValueError(
            f"Scenario '{scenario.scenario_id}' does not support media type '{asset.media_type}'"
        )
    current = [np.asarray(unit).copy() for unit in asset.units]
    trace: list[dict[str, Any]] = []
    for position, step in enumerate(scenario.steps):
        operation = _resolve(asset.media_type, step.operation)
        next_units: list[np.ndarray] = []
        for unit in current:
            next_units.append(np.asarray(operation(unit, dict(step.params))))
        current = next_units
        trace.append(
            {
                "step_index": position,
                "operation": step.operation,
                "params": dict(step.params),
                "actor_action": step.actor_action,
            }
        )
    return (
        MediaAsset(
            asset_id=asset.asset_id,
            media_type=asset.media_type,
            units=tuple(current),
            unit_ids=asset.unit_ids,
            decision_policy=asset.decision_policy,
            metadata={**asset.metadata, "scenario_id": scenario.scenario_id},
        ),
        trace,
    )


__all__ = ["register_channel_operation", "apply_user_scenario"]
