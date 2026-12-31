"""Shared configuration, media-binary discovery, and utility helpers for AutoReel Studio."""

from __future__ import annotations

import colorsys
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Sequence

# Default design & pacing tokens
DEFAULT_BPM = 92.0
DEFAULT_BG_HEX = "#0F172A"
DEFAULT_SECONDARY_BG_HEX = "#1E293B"
DEFAULT_PRIMARY_ACCENT = "#F5B731"  # Marigold gold
DEFAULT_SECONDARY_ACCENT = "#38BDF8"
DEFAULT_TEXT_HEX = "#F8FAFC"
DEFAULT_AVG_SHOT_SEC = 2.5

# 9:16 Social Safe-Zone reference coordinates on a 1080x1920 canvas
SAFE_ZONE_REF_W = 1080
SAFE_ZONE_REF_H = 1920
SAFE_ZONE_X_MIN = 120
SAFE_ZONE_X_MAX = 780
SAFE_ZONE_Y_MIN = 1126
SAFE_ZONE_Y_MAX = 1245

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = PROJECT_ROOT / "assets" / "fonts"
TEMP_DIR = PROJECT_ROOT / "temp"
OUT_DIR = PROJECT_ROOT / "out"

RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "720×1280 (9:16 Fast)": (720, 1280),
    "1080×1920 (9:16 HD)": (1080, 1920),
    "1080×1080 (1:1 Square)": (1080, 1080),
    "1920×1080 (16:9 Landscape)": (1920, 1080),
}

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".opus"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _search_windows_media_binary(exe_name: str) -> str | None:
    """Fallback lookup for Windows installs when a shell hasn't refreshed PATH."""
    if os.name != "nt":
        return None

    local_app_data = os.environ.get("LOCALAPPDATA")
    candidates: list[Path] = []
    if local_app_data:
        winget_pkgs = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.exists():
            candidates.extend(sorted(winget_pkgs.glob(f"*FFmpeg*/**/bin/{exe_name}"), reverse=True))
        winget_links = Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / exe_name
        candidates.append(winget_links)

    candidates.extend([
        Path(r"C:\ffmpeg\bin") / exe_name,
        Path(r"C:\Program Files\ffmpeg\bin") / exe_name,
    ])
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def get_binary_path(name: str) -> str:
    """Resolve an external binary (`ffmpeg` or `ffprobe`) on PATH or known install locations."""
    found = shutil.which(name)
    if found:
        return found

    exe_name = f"{name}.exe" if os.name == "nt" and not name.endswith(".exe") else name
    fallback = _search_windows_media_binary(exe_name)
    if fallback:
        return fallback

    raise RuntimeError(
        f"Required binary '{name}' was not found on PATH. "
        "Install FFmpeg (e.g., `winget install Gyan.FFmpeg` on Windows or `apt install ffmpeg` on Linux)."
    )


def get_ffmpeg_path() -> str:
    """Return the path to the ffmpeg executable."""
    return get_binary_path("ffmpeg")


def get_ffprobe_path() -> str:
    """Return the path to the ffprobe executable."""
    return get_binary_path("ffprobe")


def run_subprocess(
    cmd: Sequence[str],
    *,
    check: bool = True,
    timeout: float | None = 300.0,
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess safely with UTF-8 decoding and clear error reporting."""
    result = subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if check and result.returncode != 0:
        tail = "\n".join(result.stderr.splitlines()[-25:])
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {' '.join(str(c) for c in cmd[:8])}\n{tail}"
        )
    return result


def even_int(value: float, minimum: int = 2) -> int:
    """Round a numeric dimension down to a positive even integer for yuv420p codecs."""
    rounded = int(round(value))
    if rounded % 2 != 0:
        rounded -= 1
    return max(minimum, rounded)


def clamp(value: float, low: float, high: float) -> float:
    """Clamp value into [low, high]."""
    return max(low, min(high, value))


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert a #RRGGBB hex string to an (R, G, B) tuple."""
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    if len(cleaned) != 6:
        return (245, 183, 49)
    try:
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
    except ValueError:
        return (245, 183, 49)


def rgb_to_hex(rgb: Iterable[int]) -> str:
    """Convert an (R, G, B) sequence to an uppercase #RRGGBB hex string."""
    r, g, b = (int(clamp(c, 0, 255)) for c in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def color_luminance(rgb: tuple[int, int, int]) -> float:
    """Relative perceived brightness in [0.0, 1.0]."""
    r, g, b = rgb
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0


def color_saturation(rgb: tuple[int, int, int]) -> float:
    """HSV saturation in [0.0, 1.0]."""
    r, g, b = (c / 255.0 for c in rgb)
    _, s, _ = colorsys.rgb_to_hsv(r, g, b)
    return s


def classify_media_type(path: str | Path) -> str:
    """Infer coarse media type from file extension."""
    ext = Path(path).suffix.lower()
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    return "unknown"


def safe_zone_for_resolution(width: int, height: int) -> dict[str, int]:
    """Compute caption safe-zone bounds scaled to target resolution.

    On 9:16 vertical canvases, strictly scales the reference (1080x1920):
      x in [120, 780], y in [1126, 1245].
    On square or landscape canvases, keeps captions horizontally centered in a
    clean lower-third safe margin.
    """
    if height > width:
        sx = width / SAFE_ZONE_REF_W
        sy = height / SAFE_ZONE_REF_H
        return {
            "reference_width": SAFE_ZONE_REF_W,
            "reference_height": SAFE_ZONE_REF_H,
            "target_width": int(width),
            "target_height": int(height),
            "x_min": int(round(SAFE_ZONE_X_MIN * sx)),
            "x_max": int(round(SAFE_ZONE_X_MAX * sx)),
            "y_min": int(round(SAFE_ZONE_Y_MIN * sy)),
            "y_max": int(round(SAFE_ZONE_Y_MAX * sy)),
        }
    return {
        "reference_width": SAFE_ZONE_REF_W,
        "reference_height": SAFE_ZONE_REF_H,
        "target_width": int(width),
        "target_height": int(height),
        "x_min": int(round(width * 0.08)),
        "x_max": int(round(width * 0.92)),
        "y_min": int(round(height * 0.72)),
        "y_max": int(round(height * 0.88)),
    }


def ensure_runtime_dirs() -> None:
    """Ensure ephemeral temp/ and output out/ folders exist."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FONTS_DIR.mkdir(parents=True, exist_ok=True)


def cleanup_directory_contents(directory: Path) -> int:
    """Remove all files/subdirectories inside `directory` safely; returns item count removed."""
    if not directory.exists():
        return 0
    removed = 0
    for child in list(directory.iterdir()):
        try:
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
            removed += 1
        except OSError:
            pass
    return removed
