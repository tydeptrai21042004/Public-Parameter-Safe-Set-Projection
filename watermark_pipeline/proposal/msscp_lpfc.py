"""Support-Safe Minimax-Color Metric-Isotropic Full-Color MSSCP-LPFC.

A blind, single-image, 4096-raw-bit watermarking core for 512x512 RGB images.
The public log-polar grid is derived by matching radial and angular metric
steps.  The full RGB analysis frame contains one achromatic direction and two
principal chroma directions derived from a fixed Rec.601-weighted metric.
Every source
bit is assigned exactly once to one Fourier-magnitude carrier.

The method uses one closed-form projection and one deterministic integer
synthesis.  It has no denoising, attack classifier, attack-dependent rule,
error-correction code, repetition, CRC/resolver, synchronization pilot,
geometric transform search, iterative closure, or lattice-gain correction.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np

from watermark_pipeline.canonical.coset import (
    DEFAULT_CANONICAL_DELTA,
    INTERVAL_LOWER_FRACTION,
    INTERVAL_UPPER_FRACTION,
    decision_guards as canonical_decision_guards,
    extract_bits as canonical_extract_bits,
    project_coordinates as canonical_project_coordinates,
)

try:
    from numba import njit
except Exception:  # pragma: no cover - exercised only without optional accelerator
    njit = None

NUMBA_ACCELERATION_AVAILABLE = njit is not None

METHOD_NAME = "Support-Safe Minimax-Color Metric-Isotropic Full-Color Log-Polar Maximal Safe-Set Coset Projection"
METHOD_SHORT_NAME = "SS-MC-MI-FC-MSSCP"
METHOD_VERSION = "25.0.0"

PAYLOAD_BITS = 4096
PAYLOAD_SIDE = int(np.sqrt(PAYLOAD_BITS))
if PAYLOAD_SIDE * PAYLOAD_SIDE != PAYLOAD_BITS:
    raise RuntimeError("The public allocation law requires a square payload")

# Linear-area full-color allocation: two axis-lengths of distinct raw bits are
# carried in the achromatic field; the remaining area payload is split equally
# between the two chroma fields.  For a 64x64 watermark this is 128+1984+1984.
ACHROMATIC_CARRIERS = 2 * PAYLOAD_SIDE
CHROMATIC_CARRIERS = (PAYLOAD_BITS - ACHROMATIC_CARRIERS) // 2
FIELD_CARRIER_COUNTS = (
    ACHROMATIC_CARRIERS,
    CHROMATIC_CARRIERS,
    CHROMATIC_CARRIERS,
)
if sum(FIELD_CARRIER_COUNTS) != PAYLOAD_BITS:
    raise RuntimeError("The public full-color allocation does not sum to payload")
FIELD_COUNT = len(FIELD_CARRIER_COUNTS)
MINIMUM_SIDE = 512
LOG_RADIAL_CELLS = 35
ANGULAR_CELLS = 180
RADIAL_MIN_FRACTION = 0.25
RADIAL_MAX_FRACTION = 0.85
DEFAULT_STEP = DEFAULT_CANONICAL_DELTA
LOW_MODE_EXCLUSION_COUNT = 20
SKIPPED_LOWEST_CARRIERS = LOW_MODE_EXCLUSION_COUNT

# Start from a public orthonormal basis of the zero-sum RGB plane.
_BASE_CHROMA_BASIS = np.asarray(
    ((1.0, -1.0, 0.0), (1.0, 1.0, -2.0)), dtype=np.float64
)
_BASE_CHROMA_BASIS /= np.linalg.norm(
    _BASE_CHROMA_BASIS, axis=1, keepdims=True
)

# Derive the chroma rotation by a channel-minimax rule.  Among all
# orthonormal rotations of the zero-sum RGB plane, phi=-pi/4 uniquely
# minimizes the largest absolute RGB channel coefficient of either chroma
# axis.  This reduces the worst per-channel synthesis excursion without using
# host, payload, or attack information.
MINIMAX_CHROMA_ANGLE_RAD = -np.pi / 4.0
_MINIMAX_ROTATION = np.asarray(
    (
        (np.cos(MINIMAX_CHROMA_ANGLE_RAD), np.sin(MINIMAX_CHROMA_ANGLE_RAD)),
        (-np.sin(MINIMAX_CHROMA_ANGLE_RAD), np.cos(MINIMAX_CHROMA_ANGLE_RAD)),
    ),
    dtype=np.float64,
)
CHROMA_BASIS = _MINIMAX_ROTATION @ _BASE_CHROMA_BASIS
ACHROMATIC_AXIS = np.ones(3, dtype=np.float64) / np.sqrt(3.0)
COLOR_BASIS = np.vstack((ACHROMATIC_AXIS, CHROMA_BASIS))
MAX_CHROMA_CHANNEL_COEFFICIENT = float(np.max(np.abs(CHROMA_BASIS)))

# Retain the Rec.601 field-energy report for comparison only; it is not used
# to select the MSSCP axes or to adapt embedding strength.
REC601_WEIGHTS = np.asarray((0.299, 0.587, 0.114), dtype=np.float64)
_PERCEPTUAL_RGB_METRIC = np.diag(REC601_WEIGHTS**2)
PERCEPTUAL_FIELD_ENERGIES = np.diag(
    COLOR_BASIS @ _PERCEPTUAL_RGB_METRIC @ COLOR_BASIS.T
).copy()
PERCEPTUAL_PRINCIPAL_ANGLE_RAD = MINIMAX_CHROMA_ANGLE_RAD


for _array in (
    _BASE_CHROMA_BASIS,
    REC601_WEIGHTS,
    _PERCEPTUAL_RGB_METRIC,
    _MINIMAX_ROTATION,
    CHROMA_BASIS,
    ACHROMATIC_AXIS,
    COLOR_BASIS,
    PERCEPTUAL_FIELD_ENERGIES,
):
    _array.setflags(write=False)


@dataclass(frozen=True)
class MSSCPResearchConfig:
    """Research-only geometry used by ablation and sweep scripts.

    The public proposal adapter never accepts this object; it always uses the
    frozen V25 constants.  Exposing it here makes experiments reproducible
    without introducing attack-dependent behavior into deployment APIs.
    """

    step: float = DEFAULT_STEP
    lower_fraction: float = INTERVAL_LOWER_FRACTION
    upper_fraction: float = INTERVAL_UPPER_FRACTION


DEFAULT_RESEARCH_CONFIG = MSSCPResearchConfig()


@dataclass(frozen=True)
class MSSCPDiagnostics:
    payload_bits: int
    step: float
    lower_fraction: float
    upper_fraction: float
    carrier_count: int
    minimum_clean_decision_guard: float
    mean_clean_decision_guard: float
    changed_pixels: int
    rgb_squared_error: float
    projected_spectral_energy: float
    synthesis_clipped_cell_channels: int
    embedding_ms: float


def _validate_host(host_rgb: np.ndarray) -> np.ndarray:
    host = np.asarray(host_rgb)
    if host.ndim != 3 or host.shape[2] != 3:
        raise ValueError(f"host_rgb must be HxWx3 RGB; received {host.shape}")
    if min(host.shape[:2]) < MINIMUM_SIDE:
        raise ValueError(
            f"SS-MC-MI-FC-MSSCP requires both image sides to be at least {MINIMUM_SIDE}; "
            f"received {host.shape[:2]}"
        )
    if host.dtype != np.uint8:
        if np.any(~np.isfinite(host)) or np.min(host) < 0 or np.max(host) > 255:
            raise ValueError("host_rgb must contain finite values in [0,255]")
        host = np.rint(host).astype(np.uint8)
    return host


def _validate_bits(payload_bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(payload_bits).reshape(-1)
    if bits.size != PAYLOAD_BITS:
        raise ValueError(f"SS-MC-MI-FC-MSSCP requires exactly {PAYLOAD_BITS} raw bits")
    if np.any((bits != 0) & (bits != 1)):
        raise ValueError("payload_bits must be binary")
    return bits.astype(np.uint8, copy=False)


@lru_cache(maxsize=16)
def _geometry(height: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.indices((height, width), dtype=np.float64)
    cx = (width - 1.0) / 2.0
    cy = (height - 1.0) / 2.0
    radius = np.hypot(xx - cx, yy - cy)
    angle = np.mod(np.arctan2(yy - cy, xx - cx), 2.0 * np.pi)

    half_min_side = min(height, width) / 2.0
    radial_min = RADIAL_MIN_FRACTION * half_min_side
    radial_max = RADIAL_MAX_FRACTION * half_min_side
    annulus = (radius >= radial_min) & (radius < radial_max)

    normalized_log_radius = (
        np.log(np.maximum(radius, radial_min)) - np.log(radial_min)
    ) / (np.log(radial_max) - np.log(radial_min))
    radial_bin = np.floor(normalized_log_radius * LOG_RADIAL_CELLS).astype(np.int32)
    angular_bin = np.floor(angle * (ANGULAR_CELLS / (2.0 * np.pi))).astype(np.int32)
    radial_bin = np.clip(radial_bin, 0, LOG_RADIAL_CELLS - 1)
    angular_bin = np.clip(angular_bin, 0, ANGULAR_CELLS - 1)

    flat_pixels = np.flatnonzero(annulus.ravel())
    cell_index = (
        radial_bin.ravel()[flat_pixels] * ANGULAR_CELLS
        + angular_bin.ravel()[flat_pixels]
    )
    counts = np.bincount(
        cell_index, minlength=LOG_RADIAL_CELLS * ANGULAR_CELLS
    ).astype(np.float64)
    if np.any(counts <= 0.0):
        raise ValueError(
            "Image sampling leaves an empty public log-polar cell; use a larger image"
        )
    flat_pixels.setflags(write=False)
    cell_index.setflags(write=False)
    counts.setflags(write=False)
    return flat_pixels, cell_index, counts


@lru_cache(maxsize=8)
def _carrier_indices_for_count(count: int) -> np.ndarray:
    """Return a public low-frequency non-real rFFT bank of requested size."""
    count = int(count)
    candidates: list[tuple[float, int, int]] = []
    for radial_frequency in range(LOG_RADIAL_CELLS):
        signed_radial = min(radial_frequency, LOG_RADIAL_CELLS - radial_frequency)
        for angular_frequency in range(1, ANGULAR_CELLS // 2):
            normalized_radius = (
                (signed_radial / (LOG_RADIAL_CELLS / 2.0)) ** 2
                + (angular_frequency / (ANGULAR_CELLS / 2.0)) ** 2
            )
            candidates.append(
                (normalized_radius, radial_frequency, angular_frequency)
            )
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    # Remove the complete symmetric low-radius prefix. These modes create
    # broad same-sign cell-sum excursions and are the first to lose parity
    # under finite RGB headroom. The fixed count 25 includes both members of
    # the final radial-conjugate tie, avoiding an asymmetric carrier bank.
    selected = candidates[
        LOW_MODE_EXCLUSION_COUNT : LOW_MODE_EXCLUSION_COUNT + count
    ]
    if len(selected) != count:
        raise RuntimeError("The public carrier bank is too small")
    indices = np.asarray([(u, v) for _, u, v in selected], dtype=np.int32)
    indices.setflags(write=False)
    return indices


@lru_cache(maxsize=1)
def _carrier_indices() -> tuple[np.ndarray, ...]:
    return tuple(_carrier_indices_for_count(n) for n in FIELD_CARRIER_COUNTS)


def _analyze(host_rgb: np.ndarray) -> np.ndarray:
    height, width = host_rgb.shape[:2]
    flat_pixels, cell_index, counts = _geometry(height, width)
    rgb = host_rgb.astype(np.float64).reshape(-1, 3)[flat_pixels]
    fields = rgb @ COLOR_BASIS.T
    maps: list[np.ndarray] = []
    for field_index in range(FIELD_COUNT):
        cell_sums = np.bincount(
            cell_index,
            weights=fields[:, field_index],
            minlength=LOG_RADIAL_CELLS * ANGULAR_CELLS,
        )
        maps.append(
            (cell_sums / np.sqrt(counts)).reshape(
                LOG_RADIAL_CELLS, ANGULAR_CELLS
            )
        )
    return np.stack(maps, axis=0)


def _nearest_bit_coset(
    magnitudes: np.ndarray, bits: np.ndarray, step: float,
    lower_fraction: float, upper_fraction: float,
) -> np.ndarray:
    """Use the shared MSSCP operator after fixed image-coordinate normalization."""
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step must be a finite positive number")
    projection = canonical_project_coordinates(
        np.asarray(magnitudes, dtype=np.float64),
        bits,
        delta=float(step),
        min_coordinate=0.0,
        lower_fraction=lower_fraction,
        upper_fraction=upper_fraction,
    )
    return projection.coordinates


def _project_spectrum(
    spectrum: np.ndarray, bits: np.ndarray, step: float, carrier: np.ndarray,
    lower_fraction: float, upper_fraction: float,
) -> np.ndarray:
    projected = np.asarray(spectrum, dtype=np.complex128).copy()
    values = projected[carrier[:, 0], carrier[:, 1]]
    magnitudes = np.abs(values)
    phases = np.divide(
        values,
        magnitudes,
        out=np.ones_like(values),
        where=magnitudes > 1e-12,
    )
    targets = _nearest_bit_coset(
        magnitudes, bits, step, lower_fraction, upper_fraction
    )
    projected[carrier[:, 0], carrier[:, 1]] = phases * targets
    return projected


def _minimum_square_integer_distribution(
    values: np.ndarray, requested_sum: int
) -> tuple[np.ndarray, bool]:
    """Deterministic minimum-spread integer increments under RGB headroom."""
    base = np.asarray(values, dtype=np.int16)
    requested_sum = int(requested_sum)
    lower = -int(np.sum(base.astype(np.int64)))
    upper = int(np.sum(255 - base.astype(np.int64)))
    total = int(np.clip(requested_sum, lower, upper))
    clipped = total != requested_sum
    increments = np.zeros(base.size, dtype=np.int16)
    if total == 0:
        return increments, clipped

    sign = 1 if total > 0 else -1
    remaining = abs(total)
    headroom = (255 - base) if sign > 0 else base.copy()
    active = np.arange(base.size)
    while remaining > 0 and active.size > 0:
        available = headroom[active] - np.abs(increments[active])
        active = active[available > 0]
        if active.size == 0:
            break
        quotient, remainder = divmod(remaining, active.size)
        if quotient > 0:
            available = headroom[active] - np.abs(increments[active])
            level = max(1, min(quotient, int(np.min(available))))
            increments[active] += sign * level
            remaining -= level * active.size
        else:
            available = headroom[active] - np.abs(increments[active])
            order = active[np.argsort(-available, kind="stable")]
            chosen = order[:remainder]
            increments[chosen] += sign
            remaining -= chosen.size
    if remaining != 0:
        raise RuntimeError("Insufficient RGB headroom for deterministic synthesis")
    return increments, clipped


def _integer_synthesis_python(
    host_rgb: np.ndarray, map_deltas: np.ndarray
) -> tuple[np.ndarray, int]:
    height, width = host_rgb.shape[:2]
    flat_pixels, cell_index, counts = _geometry(height, width)
    field_cell_delta = np.stack(
        [map_deltas[q].reshape(-1) for q in range(FIELD_COUNT)], axis=1
    )
    # Exact RGB aggregate because COLOR_BASIS is a 3x3 orthonormal frame.
    target_rgb_sums = np.rint(
        (field_cell_delta * np.sqrt(counts)[:, None]) @ COLOR_BASIS
    ).astype(np.int32)

    flat = host_rgb.reshape(-1, 3).copy()
    order = np.argsort(cell_index, kind="stable")
    ordered_pixels = flat_pixels[order]
    ordered_cells = cell_index[order]
    boundaries = np.r_[
        0, np.flatnonzero(np.diff(ordered_cells)) + 1, ordered_cells.size
    ]
    clipped_channels = 0
    for position in range(boundaries.size - 1):
        pixels = ordered_pixels[boundaries[position] : boundaries[position + 1]]
        cell = int(ordered_cells[boundaries[position]])
        for channel in range(3):
            increments, clipped = _minimum_square_integer_distribution(
                flat[pixels, channel], int(target_rgb_sums[cell, channel])
            )
            clipped_channels += int(clipped)
            flat[pixels, channel] = (
                flat[pixels, channel].astype(np.int16) + increments
            ).astype(np.uint8)
    return flat.reshape(host_rgb.shape), clipped_channels


@lru_cache(maxsize=16)
def _grouped_geometry(
    height: int, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return immutable cell-group arrays for the compiled synthesis kernel."""
    flat_pixels, cell_index, _ = _geometry(height, width)
    order = np.argsort(cell_index, kind="stable")
    ordered_pixels = flat_pixels[order].astype(np.int64, copy=False)
    ordered_cells = cell_index[order].astype(np.int64, copy=False)
    boundaries = np.r_[
        0,
        np.flatnonzero(np.diff(ordered_cells)) + 1,
        ordered_cells.size,
    ].astype(np.int64)
    for array in (ordered_pixels, ordered_cells, boundaries):
        array.setflags(write=False)
    return ordered_pixels, ordered_cells, boundaries


if NUMBA_ACCELERATION_AVAILABLE:

    @njit(cache=True)
    def _integer_synthesis_kernel(
        flat: np.ndarray,
        ordered_pixels: np.ndarray,
        ordered_cells: np.ndarray,
        boundaries: np.ndarray,
        target_rgb_sums: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        """Exact native implementation of the minimum-spread synthesis."""
        output = flat.copy()
        clipped_channels = 0
        for position in range(boundaries.size - 1):
            start = boundaries[position]
            end = boundaries[position + 1]
            cell = ordered_cells[start]
            count = end - start
            for channel in range(3):
                requested_sum = int(target_rgb_sums[cell, channel])
                lower = 0
                upper = 0
                for offset in range(count):
                    pixel = ordered_pixels[start + offset]
                    value = int(output[pixel, channel])
                    lower -= value
                    upper += 255 - value

                total = requested_sum
                if total < lower:
                    total = lower
                    clipped_channels += 1
                elif total > upper:
                    total = upper
                    clipped_channels += 1
                if total == 0:
                    continue

                sign = 1 if total > 0 else -1
                remaining = total if total > 0 else -total
                increments = np.zeros(count, dtype=np.int16)
                while remaining > 0:
                    active_count = 0
                    minimum_available = 32767
                    for offset in range(count):
                        pixel = ordered_pixels[start + offset]
                        value = int(output[pixel, channel])
                        headroom = 255 - value if sign > 0 else value
                        available = headroom - abs(int(increments[offset]))
                        if available > 0:
                            active_count += 1
                            if available < minimum_available:
                                minimum_available = available
                    if active_count == 0:
                        break

                    quotient = remaining // active_count
                    if quotient > 0:
                        level = quotient
                        if level < 1:
                            level = 1
                        if level > minimum_available:
                            level = minimum_available
                        for offset in range(count):
                            pixel = ordered_pixels[start + offset]
                            value = int(output[pixel, channel])
                            headroom = 255 - value if sign > 0 else value
                            if headroom - abs(int(increments[offset])) > 0:
                                increments[offset] += sign * level
                        remaining -= level * active_count
                    else:
                        remainder = remaining
                        selected = np.zeros(count, dtype=np.uint8)
                        for _ in range(remainder):
                            best_offset = -1
                            best_available = -1
                            for offset in range(count):
                                if selected[offset] != 0:
                                    continue
                                pixel = ordered_pixels[start + offset]
                                value = int(output[pixel, channel])
                                headroom = 255 - value if sign > 0 else value
                                available = headroom - abs(int(increments[offset]))
                                if available > best_available:
                                    best_available = available
                                    best_offset = offset
                            if best_offset < 0 or best_available <= 0:
                                break
                            selected[best_offset] = 1
                            increments[best_offset] += sign
                        remaining -= remainder

                if remaining != 0:
                    raise RuntimeError("Insufficient RGB headroom for deterministic synthesis")
                for offset in range(count):
                    pixel = ordered_pixels[start + offset]
                    output[pixel, channel] = np.uint8(
                        int(output[pixel, channel]) + int(increments[offset])
                    )
        return output, clipped_channels

else:
    _integer_synthesis_kernel = None


def _integer_synthesis(
    host_rgb: np.ndarray,
    map_deltas: np.ndarray,
    *,
    use_acceleration: bool = True,
) -> tuple[np.ndarray, int]:
    """Synthesize the final uint8 image, using an exact native kernel when available."""
    if not use_acceleration or _integer_synthesis_kernel is None:
        return _integer_synthesis_python(host_rgb, map_deltas)

    height, width = host_rgb.shape[:2]
    _, _, counts = _geometry(height, width)
    ordered_pixels, ordered_cells, boundaries = _grouped_geometry(height, width)
    field_cell_delta = np.stack(
        [map_deltas[q].reshape(-1) for q in range(FIELD_COUNT)], axis=1
    )
    target_rgb_sums = np.rint(
        (field_cell_delta * np.sqrt(counts)[:, None]) @ COLOR_BASIS
    ).astype(np.int32)
    flat, clipped_channels = _integer_synthesis_kernel(
        host_rgb.reshape(-1, 3),
        ordered_pixels,
        ordered_cells,
        boundaries,
        target_rgb_sums,
    )
    return flat.reshape(host_rgb.shape), int(clipped_channels)


def warmup_msscp_lpfc(height: int = 512, width: int = 512) -> bool:
    """Compile/cache the optional native synthesis kernel before timed use."""
    if _integer_synthesis_kernel is None:
        return False
    ordered_pixels, ordered_cells, boundaries = _grouped_geometry(height, width)
    dummy = np.full((height * width, 3), 127, dtype=np.uint8)
    target = np.zeros((LOG_RADIAL_CELLS * ANGULAR_CELLS, 3), dtype=np.int32)
    _integer_synthesis_kernel(dummy, ordered_pixels, ordered_cells, boundaries, target)
    return True


def _extract_magnitudes(image: np.ndarray) -> np.ndarray:
    maps = _analyze(image)
    carrier_banks = _carrier_indices()
    chunks: list[np.ndarray] = []
    for field_index, carrier in enumerate(carrier_banks):
        spectrum = np.fft.rfft2(maps[field_index], norm="ortho")
        chunks.append(np.abs(spectrum[carrier[:, 0], carrier[:, 1]]))
    return np.concatenate(chunks)


def extract_msscp_lpfc(marked_rgb: np.ndarray, *, step: float = DEFAULT_STEP) -> np.ndarray:
    """Blindly extract 4096 bits from one image using the public fixed rule."""
    image = _validate_host(marked_rgb)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step must be a finite positive number")
    magnitudes = _extract_magnitudes(image)
    return canonical_extract_bits(magnitudes, delta=float(step))


def _decision_guards(
    marked_rgb: np.ndarray, payload_bits: np.ndarray, step: float
) -> np.ndarray:
    magnitudes = _extract_magnitudes(marked_rgb)
    return canonical_decision_guards(
        magnitudes, payload_bits, delta=float(step)
    )


def embed_msscp_lpfc(
    host_rgb: np.ndarray,
    payload_bits: np.ndarray,
    *,
    step: float = DEFAULT_STEP,
    lower_fraction: float = INTERVAL_LOWER_FRACTION,
    upper_fraction: float = INTERVAL_UPPER_FRACTION,
    verify_clean: bool = True,
    use_acceleration: bool = True,
) -> tuple[np.ndarray, MSSCPDiagnostics]:
    """Embed 4096 raw bits in one forward projection and one synthesis pass."""
    started = perf_counter()
    host = _validate_host(host_rgb)
    bits = _validate_bits(payload_bits)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step must be a finite positive number")

    maps = _analyze(host)
    map_deltas: list[np.ndarray] = []
    projected_spectral_energy = 0.0
    carrier_banks = _carrier_indices()
    offset = 0
    for field_index, (carrier, carrier_count) in enumerate(
        zip(carrier_banks, FIELD_CARRIER_COUNTS, strict=True)
    ):
        spectrum = np.fft.rfft2(maps[field_index], norm="ortho")
        chunk = bits[offset : offset + carrier_count]
        offset += carrier_count
        projected = _project_spectrum(
            spectrum, chunk, float(step), carrier,
            float(lower_fraction), float(upper_fraction),
        )
        delta_spectrum = projected - spectrum
        projected_spectral_energy += float(np.sum(np.abs(delta_spectrum) ** 2))
        projected_map = np.fft.irfft2(
            projected,
            s=(LOG_RADIAL_CELLS, ANGULAR_CELLS),
            norm="ortho",
        )
        map_deltas.append(projected_map - maps[field_index])

    marked, clipped_channels = _integer_synthesis(
        host, np.stack(map_deltas), use_acceleration=use_acceleration
    )
    if verify_clean:
        magnitudes = _extract_magnitudes(marked)
        recovered = canonical_extract_bits(magnitudes, delta=float(step))
        if not np.array_equal(recovered, bits):
            errors = int(np.count_nonzero(recovered != bits))
            raise RuntimeError(
                "The one-pass 4096-bit projection did not survive final RGB "
                f"integer synthesis ({errors} clean bit errors)."
            )
        guards = canonical_decision_guards(magnitudes, bits, delta=float(step))
    else:
        guards = np.asarray((np.nan,), dtype=np.float64)
    error = marked.astype(np.float64) - host.astype(np.float64)
    diagnostics = MSSCPDiagnostics(
        payload_bits=PAYLOAD_BITS,
        step=float(step),
        lower_fraction=float(lower_fraction),
        upper_fraction=float(upper_fraction),
        carrier_count=PAYLOAD_BITS,
        minimum_clean_decision_guard=float(np.min(guards)),
        mean_clean_decision_guard=float(np.mean(guards)),
        changed_pixels=int(np.count_nonzero(np.any(marked != host, axis=2))),
        rgb_squared_error=float(np.sum(error * error)),
        projected_spectral_energy=projected_spectral_energy,
        synthesis_clipped_cell_channels=clipped_channels,
        embedding_ms=float((perf_counter() - started) * 1000.0),
    )
    return marked, diagnostics



def _extract_achromatic_magnitudes(image: np.ndarray, bit_count: int) -> np.ndarray:
    """Extract a public carrier bank from the achromatic field only."""
    count = int(bit_count)
    if count < 1:
        raise ValueError("bit_count must be positive")
    maps = _analyze(image)
    carrier = _carrier_indices_for_count(count)
    spectrum = np.fft.rfft2(maps[0], norm="ortho")
    return np.abs(spectrum[carrier[:, 0], carrier[:, 1]])


def extract_achromatic_lpfc_chunk(
    marked_rgb: np.ndarray,
    *,
    bit_count: int,
    step: float = DEFAULT_STEP,
) -> np.ndarray:
    """Blindly extract one non-repeated payload chunk from the luma-stable field."""
    image = _validate_host(marked_rgb)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step must be a finite positive number")
    magnitudes = _extract_achromatic_magnitudes(image, int(bit_count))
    return canonical_extract_bits(magnitudes, delta=float(step))


def embed_achromatic_lpfc_chunk(
    host_rgb: np.ndarray,
    payload_bits: np.ndarray,
    *,
    step: float = DEFAULT_STEP,
    lower_fraction: float = INTERVAL_LOWER_FRACTION,
    upper_fraction: float = INTERVAL_UPPER_FRACTION,
    verify_clean: bool = True,
    use_acceleration: bool = True,
) -> tuple[np.ndarray, MSSCPDiagnostics]:
    """Embed one arbitrary-length chunk in the achromatic MSSCP analysis field.

    This is the video transport profile of the same projection family. It does
    not repeat bits: a 4096-bit video payload is split across two deterministic
    frames, 2048 distinct bits per frame.
    """
    started = perf_counter()
    host = _validate_host(host_rgb)
    bits = np.asarray(payload_bits).reshape(-1)
    if bits.size < 1:
        raise ValueError("payload_bits must not be empty")
    if np.any((bits != 0) & (bits != 1)):
        raise ValueError("payload_bits must be binary")
    bits = bits.astype(np.uint8, copy=False)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("step must be a finite positive number")

    maps = _analyze(host)
    carrier = _carrier_indices_for_count(int(bits.size))
    spectrum = np.fft.rfft2(maps[0], norm="ortho")
    projected = _project_spectrum(
        spectrum, bits, float(step), carrier,
        float(lower_fraction), float(upper_fraction),
    )
    delta_spectrum = projected - spectrum
    projected_map = np.fft.irfft2(
        projected,
        s=(LOG_RADIAL_CELLS, ANGULAR_CELLS),
        norm="ortho",
    )
    map_deltas = np.zeros_like(maps)
    map_deltas[0] = projected_map - maps[0]
    marked, clipped_channels = _integer_synthesis(
        host, map_deltas, use_acceleration=use_acceleration
    )

    if verify_clean:
        magnitudes = _extract_achromatic_magnitudes(marked, int(bits.size))
        recovered = canonical_extract_bits(magnitudes, delta=float(step))
        if not np.array_equal(recovered, bits):
            errors = int(np.count_nonzero(recovered != bits))
            raise RuntimeError(
                "The achromatic chunk projection did not survive final RGB "
                f"integer synthesis ({errors} clean bit errors)."
            )
        guards = canonical_decision_guards(magnitudes, bits, delta=float(step))
    else:
        guards = np.asarray((np.nan,), dtype=np.float64)

    error = marked.astype(np.float64) - host.astype(np.float64)
    diagnostics = MSSCPDiagnostics(
        payload_bits=int(bits.size),
        step=float(step),
        lower_fraction=float(lower_fraction),
        upper_fraction=float(upper_fraction),
        carrier_count=int(bits.size),
        minimum_clean_decision_guard=float(np.min(guards)),
        mean_clean_decision_guard=float(np.mean(guards)),
        changed_pixels=int(np.count_nonzero(np.any(marked != host, axis=2))),
        rgb_squared_error=float(np.sum(error * error)),
        projected_spectral_energy=float(np.sum(np.abs(delta_spectrum) ** 2)),
        synthesis_clipped_cell_channels=clipped_channels,
        embedding_ms=float((perf_counter() - started) * 1000.0),
    )
    return marked, diagnostics

def embed_msscp_lpfc_realtime(
    host_rgb: np.ndarray,
    payload_bits: np.ndarray,
    *,
    step: float = DEFAULT_STEP,
) -> np.ndarray:
    """Low-latency one-pass embedding after optional kernel warm-up.

    This skips only the post-embed clean self-check and diagnostic guard
    extraction.  It does not retry, repair, denoise, classify, align, or alter
    the public embedding rule.
    """
    marked, _ = embed_msscp_lpfc(
        host_rgb,
        payload_bits,
        step=step,
        verify_clean=False,
        use_acceleration=True,
    )
    return marked




__all__ = [
    "METHOD_NAME", "METHOD_SHORT_NAME", "METHOD_VERSION",
    "PAYLOAD_BITS", "MINIMUM_SIDE", "LOG_RADIAL_CELLS", "ANGULAR_CELLS",
    "RADIAL_MIN_FRACTION", "RADIAL_MAX_FRACTION", "DEFAULT_STEP",
    "LOW_MODE_EXCLUSION_COUNT", "MINIMAX_CHROMA_ANGLE_RAD",
    "MAX_CHROMA_CHANNEL_COEFFICIENT", "REC601_WEIGHTS",
    "PERCEPTUAL_FIELD_ENERGIES", "ACHROMATIC_CARRIERS",
    "CHROMATIC_CARRIERS", "FIELD_CARRIER_COUNTS", "ACHROMATIC_AXIS",
    "COLOR_BASIS", "CHROMA_BASIS", "NUMBA_ACCELERATION_AVAILABLE",
    "MSSCPResearchConfig", "DEFAULT_RESEARCH_CONFIG", "MSSCPDiagnostics",
    "warmup_msscp_lpfc", "embed_msscp_lpfc",
    "embed_msscp_lpfc_realtime", "extract_msscp_lpfc",
    "embed_achromatic_lpfc_chunk", "extract_achromatic_lpfc_chunk",
]
