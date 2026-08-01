"""Single image/payload I/O implementation for all methods and runners."""
from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

HOST_SIZE = 512
WM_SIZE = 64


def _alpha_composite_rgba_on_white(img: Image.Image) -> Image.Image:
    rgba = img.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(background, rgba).convert("RGB")


def load_rgb(path: str | Path, *, expected_size: int | None = None) -> np.ndarray:
    source = Path(path)
    image = Image.open(source)
    image = _alpha_composite_rgba_on_white(image) if image.mode == "RGBA" else image.convert("RGB")
    if expected_size is not None and image.size != (expected_size, expected_size):
        raise ValueError(
            f"RGB image must be {expected_size}x{expected_size}; got {image.size} for {source}"
        )
    array = np.asarray(image, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Image must decode to HxWx3 RGB: {source}")
    return array


def load_host_rgb(path: str | Path, size: int = HOST_SIZE) -> np.ndarray:
    return load_rgb(path, expected_size=int(size))


def load_watermark_binary(
    path: str | Path, size: int = WM_SIZE, threshold: int = 127, invert: bool = False
) -> np.ndarray:
    source = Path(path)
    image = Image.open(source)
    image = _alpha_composite_rgba_on_white(image) if image.mode == "RGBA" else image.convert("RGB")
    image = image.resize((int(size), int(size)), Image.Resampling.NEAREST).convert("L")
    values = np.asarray(image, dtype=np.uint8)
    output = np.where(values >= int(threshold), 255, 0).astype(np.uint8)
    return 255 - output if invert else output


def load_binary_plane(path: str | Path, side: int = WM_SIZE) -> np.ndarray:
    return load_watermark_binary(path, size=int(side), threshold=127, invert=False)


def save_image(path: str | Path, array: np.ndarray) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(array)
    if values.ndim == 2:
        Image.fromarray(np.clip(values, 0, 255).astype(np.uint8), mode="L").save(target)
    elif values.ndim == 3 and values.shape[2] == 3:
        Image.fromarray(np.clip(values, 0, 255).astype(np.uint8), mode="RGB").save(target)
    else:
        raise ValueError(f"Unsupported image shape for saving: {values.shape}")
    return target


def save_rgb(path: str | Path, image: np.ndarray) -> Path:
    values = np.asarray(image)
    if values.ndim != 3 or values.shape[2] != 3:
        raise ValueError(f"RGB image must be HxWx3; got {values.shape}")
    return save_image(path, values)


def save_binary_plane(path: str | Path, plane: np.ndarray) -> Path:
    return save_image(path, (np.asarray(plane) > 0).astype(np.uint8) * 255)


def list_image_files(folder: str | Path) -> list[Path]:
    directory = Path(folder)
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in extensions)


__all__ = [
    "HOST_SIZE", "WM_SIZE", "load_rgb", "load_host_rgb",
    "load_watermark_binary", "load_binary_plane", "save_image", "save_rgb",
    "save_binary_plane", "list_image_files",
]
