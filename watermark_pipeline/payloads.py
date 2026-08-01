"""Convert image, bit, audio, video, or byte payloads to the 4096-bit V21 message."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from PIL import Image

PAYLOAD_BITS = 4096


def _fingerprint_bits(payload: Any, *, domain: str) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(payload))
    header = (
        f"SS-MC-MI-FC-LPFC-V21|{domain}|{array.dtype.str}|{array.shape}|".encode(
            "utf-8"
        )
    )
    digest = hashlib.shake_256(header + array.tobytes()).digest(PAYLOAD_BITS // 8)
    return np.unpackbits(np.frombuffer(digest, dtype=np.uint8)).astype(np.uint8)


def payload_to_bits(payload: Any, *, payload_type: str = "auto") -> np.ndarray:
    """Return exactly 4096 bits.

    Images and explicit bit payloads preserve their 4096 binary values. Audio,
    video, and arbitrary byte payloads are represented by a deterministic
    4096-bit fingerprint; extraction recovers that fingerprint, not the original
    high-dimensional payload.
    """
    kind = str(payload_type).strip().lower()
    array = np.asarray(payload)

    if kind == "auto":
        if array.size == PAYLOAD_BITS and np.all((array == 0) | (array == 1)):
            kind = "bits"
        elif array.ndim in {2, 3} and array.size >= PAYLOAD_BITS:
            kind = "image"
        else:
            kind = "bytes"

    if kind in {"bits", "bit", "binary_bits"}:
        bits = array.reshape(-1)
        if bits.size != PAYLOAD_BITS:
            raise ValueError(f"Bit payload must contain exactly {PAYLOAD_BITS} values")
        if np.any((bits != 0) & (bits != 1)):
            raise ValueError("Bit payload values must be 0 or 1")
        return bits.astype(np.uint8, copy=False)

    if kind in {"image", "watermark_image"}:
        if array.ndim == 3:
            if array.shape[2] == 1:
                array = array[..., 0]
            else:
                array = (
                    0.299 * array[..., 0]
                    + 0.587 * array[..., 1]
                    + 0.114 * array[..., 2]
                )
        if array.ndim != 2:
            raise ValueError("Image watermark must be a 2-D grayscale or 3-channel array")
        if array.shape != (64, 64):
            source = np.clip(np.rint(array), 0, 255).astype(np.uint8)
            array = np.asarray(
                Image.fromarray(source, mode="L").resize(
                    (64, 64), Image.Resampling.NEAREST
                )
            )
        threshold = 0.0 if float(np.max(array)) <= 1.0 else 127.0
        return (array.astype(np.float64).reshape(-1) > threshold).astype(np.uint8)

    if kind in {"audio", "sound", "video", "bytes", "byte_stream", "generic"}:
        return _fingerprint_bits(array, domain=kind)

    raise ValueError(f"Unknown payload_type: {payload_type!r}")


def bits_to_watermark_image(bits: Any) -> np.ndarray:
    values = np.asarray(bits, dtype=np.uint8).reshape(-1)
    if values.size != PAYLOAD_BITS:
        raise ValueError(f"Expected {PAYLOAD_BITS} bits")
    return (values.reshape(64, 64) * 255).astype(np.uint8)


__all__ = ["PAYLOAD_BITS", "payload_to_bits", "bits_to_watermark_image"]
