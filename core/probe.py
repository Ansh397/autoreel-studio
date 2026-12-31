"""Deterministic media asset inspection, rotation detection, and blur triage."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core import (
    IMAGE_EXTENSIONS,
    classify_media_type,
    get_ffprobe_path,
    run_subprocess,
)

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    _HAS_CV2 = True
except ImportError:
    cv2 = None
    np = None
    _HAS_CV2 = False


def parse_fraction(rate_str: str | None) -> float:
    """Safely parse an ffprobe fractional frame rate string like '30000/1001'."""
    if not rate_str:
        return 0.0
    text = str(rate_str).strip()
    if text in {"0/0", "0", "N/A", ""}:
        return 0.0
    if "/" in text:
        num_s, den_s = text.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
            if den == 0.0:
                return 0.0
            return round(num / den, 4)
        except ValueError:
            return 0.0
    try:
        return round(float(text), 4)
    except ValueError:
        return 0.0


def extract_rotation(video_stream: dict[str, Any]) -> int:
    """Extract normalized rotation degrees in {0, 90, 180, 270} from tags or side_data_list."""
    raw_rotation: float | None = None

    tags = video_stream.get("tags") or {}
    if "rotate" in tags:
        try:
            raw_rotation = float(tags["rotate"])
        except (TypeError, ValueError):
            raw_rotation = None

    if raw_rotation is None:
        for side_data in video_stream.get("side_data_list") or []:
            if "rotation" in side_data:
                try:
                    raw_rotation = float(side_data["rotation"])
                    break
                except (TypeError, ValueError):
                    continue

    if raw_rotation is None:
        return 0

    normalized = int(round(raw_rotation)) % 360
    # Snap minor floating deviations (e.g., 89.99) to right angles
    for right_angle in (0, 90, 180, 270):
        if abs(normalized - right_angle) <= 2 or abs(normalized - 360 - right_angle) <= 2:
            return right_angle
    return normalized


def compute_blur_score(
    file_path: str | Path,
    media_type: str,
    *,
    max_width: int = 640,
) -> float | None:
    """Compute Laplacian variance on an image or middle video keyframe (low-RAM)."""
    if not _HAS_CV2:
        return None

    path_str = str(file_path)
    frame = None
    try:
        if media_type == "image":
            # imdecode supports Unicode/OneDrive paths reliably on Windows
            data = np.fromfile(path_str, dtype=np.uint8)
            frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        elif media_type == "video":
            cap = cv2.VideoCapture(path_str)
            try:
                if not cap.isOpened():
                    return None
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if frame_count > 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
                ok, grabbed = cap.read()
                if not ok or grabbed is None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, grabbed = cap.read()
                if ok and grabbed is not None:
                    frame = grabbed
            finally:
                cap.release()
        else:
            return None

        if frame is None or frame.size == 0:
            return None

        h, w = frame.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            frame = cv2.resize(
                frame,
                (max_width, max(2, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return round(score, 2)
    except Exception:
        return None


def _is_above_1080p(width: int, height: int) -> bool:
    return max(width, height) > 1920 or min(width, height) > 1080


def _describe_aspect(width: int, height: int) -> str:
    if width <= 0 or height <= 0:
        return "unknown"
    ratio = width / float(height)
    if ratio < 0.72:
        return "9:16 portrait"
    if ratio < 0.9:
        return "4:5 portrait"
    if ratio <= 1.12:
        return "1:1 square"
    if ratio <= 1.45:
        return "4:3 landscape"
    return "16:9 landscape"


def build_asset_warnings(
    meta: dict[str, Any],
    target_resolution: tuple[int, int] = (1080, 1920),
    blur_warn_threshold: float = 55.0,
) -> list[dict[str, str]]:
    """Build structured, actionable UI warning badges for a probed asset."""
    warnings: list[dict[str, str]] = []
    media_type = meta["media_type"]
    duration = float(meta.get("duration") or 0.0)
    disp_w = int(meta.get("display_width") or 0)
    disp_h = int(meta.get("display_height") or 0)
    rotation = int(meta.get("rotation") or 0)
    blur_score = meta.get("blur_score")

    if media_type in {"video", "audio"} and 0.0 <= duration < 1.5:
        warnings.append({
            "level": "warn",
            "code": "WARN_SHORT_CLIP",
            "message": f"Short clip ({duration:.2f}s < 1.5s) — may feel abrupt in the timeline.",
        })

    if media_type == "video" and not meta.get("has_audio"):
        warnings.append({
            "level": "warn",
            "code": "WARN_NO_AUDIO",
            "message": "No audio track detected — background music or voiceover will drive audio.",
        })

    if media_type in {"video", "image"} and disp_w > 0 and disp_h > 0:
        if _is_above_1080p(disp_w, disp_h):
            warnings.append({
                "level": "warn",
                "code": "WARN_HIGH_RES",
                "message": (
                    f"High resolution ({disp_w}×{disp_h} > 1080p) — enable auto-downscale "
                    "to protect RAM on Streamlit Cloud."
                ),
            })

    if rotation in {90, 270}:
        warnings.append({
            "level": "info",
            "code": "INFO_ROTATION",
            "message": (
                f"Smartphone rotation metadata ({rotation}°) detected — "
                f"upright display size is {disp_w}×{disp_h}."
            ),
        })
    elif rotation == 180:
        warnings.append({
            "level": "info",
            "code": "INFO_ROTATION_180",
            "message": "Upside-down rotation metadata (180°) detected — auto-oriented upright.",
        })

    if media_type in {"video", "image"} and disp_w > 0 and disp_h > 0:
        target_w, target_h = target_resolution
        src_ratio = disp_w / float(disp_h)
        tgt_ratio = target_w / float(target_h)
        if abs(src_ratio - tgt_ratio) / max(tgt_ratio, 0.01) > 0.22:
            warnings.append({
                "level": "info",
                "code": "INFO_ASPECT_MISMATCH",
                "message": (
                    f"Aspect ratio mismatch ({_describe_aspect(disp_w, disp_h)} vs "
                    f"{_describe_aspect(target_w, target_h)}) — blurred ambient backdrop recommended."
                ),
            })

    if blur_score is not None and blur_score < blur_warn_threshold:
        severity = "severe" if blur_score < 25.0 else "soft/blurry"
        warnings.append({
            "level": "warn",
            "code": "WARN_BLURRY",
            "message": f"Possible blur detected (Laplacian variance {blur_score:.1f} — {severity}).",
        })

    return warnings


def probe_asset(
    file_path: str | Path,
    *,
    target_resolution: tuple[int, int] = (1080, 1920),
    compute_blur: bool = True,
    blur_warn_threshold: float = 55.0,
) -> dict[str, Any]:
    """Inspect a video, audio, or image file deterministically via ffprobe JSON."""
    path = Path(file_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Asset not found: {path}")

    ffprobe = get_ffprobe_path()
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    res = run_subprocess(cmd, check=True, timeout=60.0)
    payload = json.loads(res.stdout or "{}")

    streams = payload.get("streams") or []
    fmt = payload.get("format") or {}

    video_stream = next(
        (s for s in streams if s.get("codec_type") == "video" and (s.get("disposition") or {}).get("attached_pic") != 1),
        None,
    )
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    ext_type = classify_media_type(path)
    if ext_type == "image" or (path.suffix.lower() in IMAGE_EXTENSIONS):
        media_type = "image"
    elif video_stream is not None and str(fmt.get("format_name", "")).lower() not in {"image2", "png_pipe", "jpeg_pipe", "webp_pipe"}:
        media_type = "video"
    elif video_stream is not None:
        media_type = "image"
    elif audio_stream is not None:
        media_type = "audio"
    else:
        media_type = ext_type

    width = int(video_stream.get("width") or 0) if video_stream else 0
    height = int(video_stream.get("height") or 0) if video_stream else 0
    rotation = extract_rotation(video_stream) if video_stream else 0

    if rotation in {90, 270}:
        display_width, display_height = height, width
    else:
        display_width, display_height = width, height

    fps = 0.0
    if video_stream and media_type == "video":
        fps = parse_fraction(video_stream.get("r_frame_rate"))
        if fps <= 0.0 or fps > 240.0:
            fps = parse_fraction(video_stream.get("avg_frame_rate"))

    duration = 0.0
    if media_type != "image":
        raw_dur = fmt.get("duration") or (video_stream or {}).get("duration") or (audio_stream or {}).get("duration")
        try:
            duration = max(0.0, round(float(raw_dur), 3)) if raw_dur not in {None, "N/A", ""} else 0.0
        except (TypeError, ValueError):
            duration = 0.0

    size_bytes = 0
    try:
        size_bytes = int(fmt.get("size") or path.stat().st_size)
    except (TypeError, ValueError, OSError):
        size_bytes = path.stat().st_size if path.exists() else 0

    sample_rate = 0
    channels = 0
    audio_codec = None
    if audio_stream:
        audio_codec = audio_stream.get("codec_name")
        try:
            sample_rate = int(audio_stream.get("sample_rate") or 0)
        except (TypeError, ValueError):
            sample_rate = 0
        try:
            channels = int(audio_stream.get("channels") or 0)
        except (TypeError, ValueError):
            channels = 0

    blur_score = compute_blur_score(path, media_type) if compute_blur and media_type in {"video", "image"} else None
    if blur_score is None:
        blur_flag = "unavailable" if media_type in {"video", "image"} else "n/a"
    elif blur_score < 25.0:
        blur_flag = "severe"
    elif blur_score < blur_warn_threshold:
        blur_flag = "blurry"
    elif blur_score < 120.0:
        blur_flag = "soft"
    else:
        blur_flag = "sharp"

    target_w, target_h = target_resolution
    aspect_mismatch = False
    if media_type in {"video", "image"} and display_width > 0 and display_height > 0:
        src_ratio = display_width / float(display_height)
        tgt_ratio = target_w / float(target_h)
        aspect_mismatch = abs(src_ratio - tgt_ratio) / max(tgt_ratio, 0.01) > 0.22

    meta: dict[str, Any] = {
        "filename": path.name,
        "path": str(path),
        "media_type": media_type,
        "width": width,
        "height": height,
        "display_width": display_width,
        "display_height": display_height,
        "rotation": rotation,
        "needs_rotation": rotation != 0,
        "aspect_label": _describe_aspect(display_width, display_height) if media_type in {"video", "image"} else "audio",
        "aspect_mismatch": aspect_mismatch,
        "fps": fps,
        "duration": duration,
        "video_codec": video_stream.get("codec_name") if video_stream else None,
        "pix_fmt": video_stream.get("pix_fmt") if video_stream else None,
        "has_audio": audio_stream is not None,
        "audio_codec": audio_codec,
        "sample_rate": sample_rate,
        "channels": channels,
        "file_size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
        "blur_score": blur_score,
        "blur_flag": blur_flag,
        "above_1080p": _is_above_1080p(display_width, display_height) if media_type in {"video", "image"} else False,
    }
    meta["warnings"] = build_asset_warnings(
        meta,
        target_resolution=target_resolution,
        blur_warn_threshold=blur_warn_threshold,
    )
    return meta


def probe_assets(
    file_paths: list[str | Path],
    *,
    target_resolution: tuple[int, int] = (1080, 1920),
    compute_blur: bool = True,
) -> list[dict[str, Any]]:
    """Probe multiple asset files in order."""
    return [
        probe_asset(fp, target_resolution=target_resolution, compute_blur=compute_blur)
        for fp in file_paths
    ]
