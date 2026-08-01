from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .types import JourneyStep, UserScenario


def _step(operation: str, actor_action: str, **params: Any) -> JourneyStep:
    return JourneyStep(operation=operation, params=params, actor_action=actor_action)


RASTER_SCENARIOS: tuple[UserScenario, ...] = (
    UserScenario(
        scenario_id="local_archive",
        display_name="Local archive round trip",
        actor="content owner",
        user_goal="Save a protected asset locally and open it later",
        supported_media=("image", "document_pages", "video_frames"),
        steps=(_step("none", "Save and reopen without intentional editing"),),
        expected_outcome="recover",
        category="storage",
        description="Control journey representing a lossless local workflow.",
    ),
    UserScenario(
        scenario_id="messaging_share",
        display_name="Messaging-app share",
        actor="ordinary recipient",
        user_goal="Receive an image or page forwarded through a chat application",
        supported_media=("image", "document_pages", "video_frames"),
        steps=(
            _step("resize", "The app generates a smaller delivery copy", factor=0.90),
            _step("jpeg", "The app recompresses the uploaded media", quality=85),
        ),
        expected_outcome="recover",
        category="benign_distribution",
        description="Models a common resize-and-recompress messaging path.",
    ),
    UserScenario(
        scenario_id="social_media_post",
        display_name="Social-media upload and repost",
        actor="social-media user",
        user_goal="Verify a downloaded copy after platform processing and one repost",
        supported_media=("image", "document_pages", "video_frames"),
        steps=(
            _step("resize", "The platform normalizes resolution", factor=0.75),
            _step("jpeg_recompression", "The platform and repost each recompress the file", quality=80, cycles=2),
            _step("sharpen", "The platform applies light output sharpening", factor=1.15),
        ),
        expected_outcome="detect",
        category="platform_distribution",
        description="A deterministic platform-style two-generation distribution journey.",
    ),
    UserScenario(
        scenario_id="cloud_preview",
        display_name="Cloud preview download",
        actor="cloud-storage user",
        user_goal="Verify a preview-sized copy downloaded instead of the original",
        supported_media=("image", "document_pages", "video_frames"),
        steps=(
            _step("resize", "The service creates a preview", factor=0.67),
            _step("webp", "The preview is encoded as WebP", quality=75),
        ),
        expected_outcome="detect",
        category="platform_distribution",
        description="Models cloud thumbnail/preview generation.",
    ),
    UserScenario(
        scenario_id="screen_capture_repost",
        display_name="Screen capture and repost",
        actor="secondary publisher",
        user_goal="Check whether provenance survives a screenshot-like copy",
        supported_media=("image", "document_pages", "video_frames"),
        steps=(
            _step("screen_capture", "The user captures the displayed content", scale=0.82, gamma=1.05, jpeg_quality=85),
        ),
        expected_outcome="detect",
        category="reproduction",
        description="Approximates display capture, resampling, tone drift, sharpening and JPEG encoding.",
    ),
    UserScenario(
        scenario_id="office_print_scan",
        display_name="Office print-scan cycle",
        actor="office worker",
        user_goal="Verify a page after printing and scanning",
        supported_media=("image", "document_pages"),
        steps=(
            _step(
                "print_scan",
                "The page is printed, scanned and saved as a compressed image",
                degrees=0.4,
                blur_radius=0.6,
                noise_sigma=1.5,
                contrast_factor=1.03,
                jpeg_quality=88,
                seed=123,
            ),
        ),
        expected_outcome="detect",
        category="physical_reproduction",
        description="Deterministic approximation of a mild office print-scan path.",
    ),
    UserScenario(
        scenario_id="casual_edit_then_share",
        display_name="Casual crop, enhancement and share",
        actor="non-expert editor",
        user_goal="Verify content after a typical quick edit before sharing",
        supported_media=("image", "document_pages", "video_frames"),
        steps=(
            _step("crop_resize", "The user crops the borders", keep=0.90),
            _step("brightness", "The user slightly brightens the media", factor=1.08),
            _step("jpeg", "The editor exports a JPEG copy", quality=82),
        ),
        expected_outcome="detect",
        category="user_editing",
        description="Models a realistic non-malicious edit-and-export workflow.",
    ),
)


AUDIO_SCENARIOS: tuple[UserScenario, ...] = (
    UserScenario(
        scenario_id="audio_local_archive",
        display_name="Lossless PCM archive",
        actor="audio owner",
        user_goal="Save and reopen the marked PCM stream without transcoding",
        supported_media=("audio",),
        steps=(_step("none", "Save and reopen a WAV/PCM copy"),),
        expected_outcome="recover",
        category="storage",
        description="Lossless control journey for mono PCM audio.",
    ),
    UserScenario(
        scenario_id="audio_volume_normalization",
        display_name="Volume normalization",
        actor="audio application",
        user_goal="Normalize playback level before distribution",
        supported_media=("audio",),
        steps=(_step("gain", "Apply a global level change", factor=0.75),),
        expected_outcome="recover",
        category="benign_processing",
        description="Tests gain invariance of the pairwise log-spectral decision.",
    ),
    UserScenario(
        scenario_id="audio_resample_share",
        display_name="48 kHz to 44.1 kHz share round trip",
        actor="media application",
        user_goal="Transcode between common sample rates and return to 48 kHz",
        supported_media=("audio",),
        steps=(
            _step(
                "resample_roundtrip",
                "Resample 48 kHz to 44.1 kHz and decode back to 48 kHz",
                source_rate=48000,
                intermediate_rate=44100,
            ),
        ),
        expected_outcome="recover",
        category="format_conversion",
        description="Polyphase sample-rate conversion round trip.",
    ),
    UserScenario(
        scenario_id="audio_mp3_share",
        display_name="MP3 128 kb/s share",
        actor="messaging or streaming application",
        user_goal="Share a lossy-compressed audio copy",
        supported_media=("audio",),
        steps=(
            _step(
                "mp3_roundtrip",
                "Encode to MP3 at 128 kb/s and decode to mono PCM",
                sample_rate=48000,
                bitrate="128k",
            ),
        ),
        expected_outcome="detect",
        category="lossy_distribution",
        description="Actual FFmpeg MP3 encode/decode, not a hand-made image proxy.",
    ),
    UserScenario(
        scenario_id="audio_voice_note_share",
        display_name="Voice-note processing proxy",
        actor="messaging application",
        user_goal="Apply bandwidth limiting and moderate channel noise",
        supported_media=("audio",),
        steps=(
            _step(
                "lowpass",
                "Limit bandwidth to a voice-note-like range",
                sample_rate=48000,
                cutoff_hz=10000,
                order=6,
            ),
            _step(
                "awgn",
                "Add moderate channel noise",
                snr_db=30.0,
                seed=123,
            ),
        ),
        expected_outcome="detect",
        category="messaging_distribution",
        description="Deterministic low-pass plus 30 dB AWGN workflow proxy.",
    ),
)

BUILTIN_SCENARIOS: tuple[UserScenario, ...] = RASTER_SCENARIOS + AUDIO_SCENARIOS


def scenario_from_mapping(value: dict[str, Any]) -> UserScenario:
    return UserScenario(
        scenario_id=str(value["scenario_id"]),
        display_name=str(value.get("display_name", value["scenario_id"])),
        actor=str(value.get("actor", "user")),
        user_goal=str(value.get("user_goal", "Recover or detect the watermark")),
        supported_media=tuple(value.get("supported_media", ("image",))),
        steps=tuple(
            JourneyStep(
                operation=str(step["operation"]),
                params=dict(step.get("params", {})),
                actor_action=str(step.get("actor_action", "")),
            )
            for step in value.get("steps", [])
        ),
        expected_outcome=str(value.get("expected_outcome", "recover")),
        category=str(value.get("category", "custom")),
        description=str(value.get("description", "")),
    )


def load_scenarios(path: str | Path | None = None) -> tuple[UserScenario, ...]:
    if path is None:
        return BUILTIN_SCENARIOS
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data.get("scenarios", data) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError("Scenario configuration must contain a list")
    return tuple(scenario_from_mapping(dict(row)) for row in rows)


def select_scenarios(
    selector: str | Iterable[str],
    *,
    scenarios: tuple[UserScenario, ...] | None = None,
    media_type: str | None = None,
) -> tuple[UserScenario, ...]:
    available = scenarios or BUILTIN_SCENARIOS
    if media_type is not None:
        media_key = str(media_type).strip().lower()
        available = tuple(
            item for item in available if media_key in item.supported_media
        )
    if isinstance(selector, str):
        key = selector.strip().lower()
        if key in {"all", "real_world", "default"}:
            return available
        if key == "quick":
            if media_type is not None and str(media_type).strip().lower() == "audio":
                wanted = {
                    "audio_local_archive",
                    "audio_volume_normalization",
                    "audio_mp3_share",
                }
            else:
                wanted = {"local_archive", "messaging_share", "social_media_post"}
        else:
            wanted = {part.strip() for part in selector.split(",") if part.strip()}
    else:
        wanted = {str(part).strip() for part in selector if str(part).strip()}
    selected = tuple(item for item in available if item.scenario_id in wanted)
    missing = wanted - {item.scenario_id for item in selected}
    if missing:
        raise KeyError(f"Unknown real-world scenarios: {', '.join(sorted(missing))}")
    if not selected:
        raise ValueError("No real-world scenarios selected")
    return selected


__all__ = ["RASTER_SCENARIOS", "AUDIO_SCENARIOS", "BUILTIN_SCENARIOS", "load_scenarios", "select_scenarios", "scenario_from_mapping"]
