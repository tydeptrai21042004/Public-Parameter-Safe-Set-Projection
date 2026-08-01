"""Medium-specific realizations of the common semantic journey grammar."""
from __future__ import annotations

import io
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from scipy.signal import butter, resample_poly, sosfilt

from .grammar import JourneyExecution, JourneyTemplate, RealizedStep, SemanticOperation as O


def _media_key(media_type: str) -> str:
    key = str(media_type).strip().lower()
    return {"video_frames": "video", "pcm16": "audio", "bytes": "binary"}.get(key, key)


def _image_u8(value: Any) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("raster journey input must be HxWx3")
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def _raster_apply(image: np.ndarray, operation: O, severity: float, seed: int) -> tuple[np.ndarray, str, dict]:
    source = _image_u8(image)
    h, w = source.shape[:2]
    if operation == O.RECONTAINERIZE:
        return source.copy(), "raster_lossless_copy_v1", {}
    if operation == O.RESAMPLE:
        factor = max(0.55, 1.0 - 0.55 * severity)
        small = cv2.resize(source, (max(8, round(w * factor)), max(8, round(h * factor))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), "raster_down_up_v1", {"factor": factor}
    if operation == O.LOSSY_ENCODE:
        if severity <= 0.0:
            return source.copy(), "jpeg_roundtrip_v1", {"quality": 100, "lossless_zero_severity": True}
        quality = int(round(100 - 60 * severity))
        buffer = io.BytesIO()
        Image.fromarray(source).save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return np.asarray(Image.open(buffer).convert("RGB"), dtype=np.uint8), "jpeg_roundtrip_v1", {"quality": quality}
    if operation == O.LEVEL_MAP:
        factor = 1.0 + 0.30 * severity
        output = ImageEnhance.Brightness(Image.fromarray(source)).enhance(factor)
        return np.asarray(output, dtype=np.uint8), "raster_brightness_v1", {"factor": factor}
    if operation == O.LOCAL_FILTER:
        if severity <= 0.0:
            return source.copy(), "raster_gaussian_v1", {"radius": 0.0}
        radius = 1.2 * severity
        output = Image.fromarray(source).filter(ImageFilter.GaussianBlur(radius=radius))
        return np.asarray(output, dtype=np.uint8), "raster_gaussian_v1", {"radius": radius}
    if operation == O.CROP_OR_TRIM:
        keep = max(0.70, 1.0 - 0.25 * severity)
        hh, ww = max(8, round(h * keep)), max(8, round(w * keep))
        y0, x0 = (h - hh) // 2, (w - ww) // 2
        crop = source[y0:y0 + hh, x0:x0 + ww]
        return cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC), "raster_center_crop_v1", {"keep": keep}
    if operation == O.CAPTURE:
        rng = np.random.default_rng(seed)
        factor = max(0.65, 1.0 - 0.35 * severity)
        small = cv2.resize(source, (round(w * factor), round(h * factor)), interpolation=cv2.INTER_AREA)
        output = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float64)
        output = 255.0 * np.power(np.clip(output / 255.0, 0.0, 1.0), 1.0 + 0.08 * severity)
        output += rng.normal(0.0, 5.0 * severity, output.shape)
        return np.clip(np.rint(output), 0, 255).astype(np.uint8), "raster_capture_proxy_v1", {"factor": factor, "seed": seed}
    if operation == O.CORRUPT:
        if severity <= 0.0:
            return source.copy(), "pcm_awgn_v1", {"lossless_zero_severity": True}
        rng = np.random.default_rng(seed)
        sigma = 0.5 + 5.0 * severity
        output = source.astype(np.float64) + rng.normal(0.0, sigma, source.shape)
        return np.clip(np.rint(output), 0, 255).astype(np.uint8), "raster_awgn_v1", {"sigma": sigma, "seed": seed}
    raise KeyError(operation)


def _audio_apply(audio: Any, operation: O, severity: float, seed: int) -> tuple[np.ndarray, str, dict]:
    source = np.asarray(audio)
    if source.ndim != 1 or source.dtype != np.int16:
        raise ValueError("audio journey input must be mono int16 PCM")
    x = source.astype(np.float64)
    sr = 48_000
    if operation == O.RECONTAINERIZE:
        return source.copy(), "pcm_copy_v1", {}
    if operation == O.RESAMPLE:
        intermediate = int(round(sr * (1.0 - 0.12 * severity)))
        down = resample_poly(x, intermediate, sr)
        up = resample_poly(down, sr, intermediate)
        up = np.pad(up, (0, max(0, source.size - up.size)))[:source.size]
        return np.clip(np.rint(up), -32768, 32767).astype(np.int16), "pcm_resample_roundtrip_v1", {"intermediate_rate": intermediate}
    if operation == O.LOSSY_ENCODE:
        if severity <= 0.0:
            return source.copy(), "pcm_lossy_proxy_v1", {"lossless_zero_severity": True}
        cutoff = max(4_000.0, 23_500.0 - 16_000.0 * severity)
        sos = butter(6, cutoff, btype="low", fs=sr, output="sos")
        filtered = sosfilt(sos, x)
        quantizer = max(1, int(round(1 + 24 * severity)))
        output = np.rint(filtered / quantizer) * quantizer
        return np.clip(output, -32768, 32767).astype(np.int16), "pcm_lossy_proxy_v1", {"cutoff_hz": cutoff, "quantizer": quantizer}
    if operation == O.LEVEL_MAP:
        factor = 1.0 - 0.35 * severity
        return np.clip(np.rint(x * factor), -32768, 32767).astype(np.int16), "pcm_gain_v1", {"factor": factor}
    if operation == O.LOCAL_FILTER:
        if severity <= 0.0:
            return source.copy(), "pcm_lowpass_v1", {"cutoff_hz": 24_000.0}
        cutoff = max(5_000.0, 23_500.0 - 14_000.0 * severity)
        sos = butter(4, cutoff, btype="low", fs=sr, output="sos")
        return np.clip(np.rint(sosfilt(sos, x)), -32768, 32767).astype(np.int16), "pcm_lowpass_v1", {"cutoff_hz": cutoff}
    if operation == O.CROP_OR_TRIM:
        count = int(round(source.size * min(0.02, 0.02 * severity)))
        output = np.pad(source[count:], (0, count)) if count else source.copy()
        return output.astype(np.int16), "pcm_trim_pad_v1", {"trim_samples": count}
    if operation == O.CAPTURE:
        if severity <= 0.0:
            return source.copy(), "pcm_capture_proxy_v1", {"lossless_zero_severity": True}
        sos = butter(5, 20_000.0 - 10_000.0 * severity, btype="low", fs=sr, output="sos")
        filtered = sosfilt(sos, x)
        rng = np.random.default_rng(seed)
        power = max(float(np.mean(filtered * filtered)), 1.0)
        snr = 50.0 - 25.0 * severity
        noise = rng.normal(0.0, np.sqrt(power / 10 ** (snr / 10.0)), source.shape)
        return np.clip(np.rint(filtered + noise), -32768, 32767).astype(np.int16), "pcm_capture_proxy_v1", {"snr_db": snr, "seed": seed}
    if operation == O.CORRUPT:
        if severity <= 0.0:
            return source.copy(), "pcm_awgn_v1", {"lossless_zero_severity": True}
        rng = np.random.default_rng(seed)
        power = max(float(np.mean(x * x)), 1.0)
        snr = 55.0 - 30.0 * severity
        noise = rng.normal(0.0, np.sqrt(power / 10 ** (snr / 10.0)), source.shape)
        return np.clip(np.rint(x + noise), -32768, 32767).astype(np.int16), "pcm_awgn_v1", {"snr_db": snr, "seed": seed}
    raise KeyError(operation)


def _binary_apply(stream: Any, operation: O, severity: float, seed: int) -> tuple[np.ndarray, str, dict]:
    source = np.asarray(stream, dtype=np.uint8).reshape(-1).copy()
    rng = np.random.default_rng(seed)
    if operation == O.RECONTAINERIZE:
        return source, "byte_copy_v1", {}
    rate = int(round(source.size * (0.55 * severity)))
    indices = (
        rng.choice(source.size, size=min(rate, source.size), replace=False)
        if rate > 0
        else np.empty(0, dtype=np.int64)
    )
    output = source.copy()
    if operation == O.RESAMPLE:
        # Deterministic block repacking leaves values unchanged but changes no
        # semantic content in the raw mutable-array model.
        return output, "byte_repack_v1", {"block_size": int(64 + 192 * severity)}
    if operation == O.LOSSY_ENCODE:
        if severity <= 0.0:
            return output, "byte_lowbit_quantize_v1", {"edited_bytes": 0, "cleared_low_bits": 0, "seed": seed}
        mask_bits = min(4, int(np.ceil(4 * severity)))
        output[indices] &= np.uint8((0xFF << mask_bits) & 0xFF)
        return output, "byte_lowbit_quantize_v1", {"edited_bytes": int(indices.size), "cleared_low_bits": mask_bits, "seed": seed}
    if operation == O.LEVEL_MAP:
        offset = int(round(4 * severity))
        output[indices] = np.clip(output[indices].astype(np.int16) + offset, 0, 255).astype(np.uint8)
        return output, "byte_bounded_offset_v1", {"edited_bytes": int(indices.size), "offset": offset, "seed": seed}
    if operation == O.LOCAL_FILTER:
        if severity <= 0.0:
            return output, "byte_local_quantize_v1", {"edited_bytes": 0, "seed": seed}
        output[indices] = (output[indices] & np.uint8(0xFC))
        return output, "byte_local_quantize_v1", {"edited_bytes": int(indices.size), "seed": seed}
    if operation == O.CROP_OR_TRIM:
        # Preserve length and location contract; replace a bounded prefix with
        # zero padding to model a damaged/truncated packet region.
        count = int(round(64 * severity))
        output[:count] = 0
        return output, "byte_prefix_damage_v1", {"bytes": count}
    if operation in {O.CAPTURE, O.CORRUPT}:
        if severity <= 0.0:
            return output, "byte_lsb_corruption_v1", {"edited_bytes": 0, "seed": seed}
        output[indices] ^= np.uint8(1)
        return output, "byte_lsb_corruption_v1", {"edited_bytes": int(indices.size), "seed": seed}
    raise KeyError(operation)


def _apply_one(media: Any, media_type: str, operation: O, severity: float, seed: int):
    if media_type == "image":
        return _raster_apply(media, operation, severity, seed)
    if media_type == "video":
        frames = np.asarray(media)
        outputs = []
        implementation = None
        params = None
        for index, frame in enumerate(frames):
            output, implementation, params = _raster_apply(frame, operation, severity, seed + index)
            outputs.append(output)
        return np.stack(outputs), f"video_framewise__{implementation}", params or {}
    if media_type == "audio":
        return _audio_apply(media, operation, severity, seed)
    if media_type == "binary":
        return _binary_apply(media, operation, severity, seed)
    raise ValueError(f"unsupported journey media type: {media_type}")


def apply_typed_journey(
    media: Any,
    *,
    media_type: str,
    journey: JourneyTemplate,
    seed: int = 12345,
    severity_map: dict[str, Any] | None = None,
) -> JourneyExecution:
    key = _media_key(media_type)
    current = np.asarray(media).copy()
    trace: list[RealizedStep] = []
    from .severity import resolve_native_severity

    for position, operation in enumerate(journey.operations):
        native_severity, calibration = resolve_native_severity(
            severity_map,
            media_type=key,
            operation=operation.operation.value,
            semantic_severity=float(operation.severity),
        )
        current, implementation, parameters = _apply_one(
            current,
            key,
            operation.operation,
            native_severity,
            seed + position * 1009,
        )
        trace_parameters = {
            **parameters,
            "semantic_severity": float(operation.severity),
            "native_severity": native_severity,
        }
        if calibration is not None:
            trace_parameters["calibration_target_nrmse"] = calibration["target_nrmse"]
            trace_parameters["calibration_observed_nrmse"] = calibration["observed_nrmse"]
        trace.append(
            RealizedStep(
                semantic_operation=operation.operation,
                media_type=key,
                severity=float(operation.severity),
                implementation_id=implementation,
                parameters=trace_parameters,
            )
        )
    return JourneyExecution(journey.journey_id, key, current, tuple(trace))


__all__ = ["apply_typed_journey"]
