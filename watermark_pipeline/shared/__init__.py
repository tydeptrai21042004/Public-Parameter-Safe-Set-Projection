"""Shared experiment infrastructure used by every baseline and proposal."""
from .attacks import AttackConfig, apply_attack, default_attack_suite
from .io import (
    HOST_SIZE, WM_SIZE, list_image_files, load_binary_plane, load_host_rgb,
    load_rgb, load_watermark_binary, save_binary_plane, save_image, save_rgb,
)
from .metrics import *  # noqa: F401,F403

__all__ = [
    "AttackConfig", "apply_attack", "default_attack_suite",
    "HOST_SIZE", "WM_SIZE", "list_image_files", "load_binary_plane",
    "load_host_rgb", "load_rgb", "load_watermark_binary",
    "save_binary_plane", "save_image", "save_rgb",
]
