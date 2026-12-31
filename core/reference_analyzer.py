"""Reference-reel dissection: BPM/beat tracking, palette extraction, and shot cadence."""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from core import (
    DEFAULT_AVG_SHOT_SEC,
    DEFAULT_BG_HEX,
    DEFAULT_BPM,
    DEFAULT_PRIMARY_ACCENT,
    DEFAULT_SECONDARY_ACCENT,
    color_luminance,
    color_saturation,
    get_ffmpeg_path,
    rgb_to_hex,
    run_subprocess,
    safe_zone_for_resolution,
)
from core.probe import probe_asset

try:
    import librosa  # type: ignore

    _HAS_LIBROSA = True
except ImportError:
    librosa = None
    _HAS_LIBROSA = False

_PTS_TIME_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")


def _synthetic_beats(bpm: float, duration_sec: float) -> list[float]:
    if bpm <= 0 or duration_sec <= 0:
        return []
    step = 60.0 / bpm
    beats: list[float] = []
    t = 0.0
    while t < duration_sec:
        beats.append(round(t, 3))
        t += step
    return beats


def default_style_blueprint(
    *,
    target_duration: float = 15.0,
    resolution: tuple[int, int] = (1080, 1920),
    reason: str = "No reference reel or background audio provided; using defaults.",
) -> dict[str, Any]:
    """Return a deterministic fallback style blueprint (92 BPM, marigold gold accent)."""
    w, h = resolution
    return {
        "source_filename": None,
        "duration_sec": round(float(target_duration), 3),
        "bpm": DEFAULT_BPM,
        "beat_times": _synthetic_beats(DEFAULT_BPM, target_duration),
        "scene_cuts": [],
        "avg_shot_duration_sec": DEFAULT_AVG_SHOT_SEC,
        "palette": {
            "background_hex": DEFAULT_BG_HEX,
            "primary_accent_hex": DEFAULT_PRIMARY_ACCENT,
            "secondary_accent_hex": DEFAULT_SECONDARY_ACCENT,
            "all_hexes": [DEFAULT_BG_HEX, "#1E293B", DEFAULT_PRIMARY_ACCENT, DEFAULT_SECONDARY_ACCENT, "#F8FAFC"],
        },
        "safe_zone": safe_zone_for_resolution(w, h),
        "used_fallback": True,
        "notes": [reason],
    }


def extract_beats_and_bpm(
    media_path: str | Path,
    duration_hint: float = 0.0,
) -> tuple[float, list[float], list[str]]:
    """Extract 22,050 Hz mono WAV via FFmpeg and track beats with librosa."""
    notes: list[str] = []
    if not _HAS_LIBROSA:
        notes.append("librosa unavailable; using default 92 BPM beat grid.")
        return DEFAULT_BPM, _synthetic_beats(DEFAULT_BPM, max(duration_hint, 10.0)), notes

    ffmpeg = get_ffmpeg_path()
    with tempfile.TemporaryDirectory(prefix="autoreel_beat_") as tmp:
        wav_path = Path(tmp) / "audio_22k.wav"
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(media_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "22050",
            "-t",
            "180",  # Cap analysis window at 3 min to stay lightweight on Cloud RAM
            "-f",
            "wav",
            str(wav_path),
        ]
        res = run_subprocess(cmd, check=False, timeout=90.0)
        if res.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size < 1024:
            notes.append("Could not extract audio for beat tracking; using 92 BPM fallback.")
            return DEFAULT_BPM, _synthetic_beats(DEFAULT_BPM, max(duration_hint, 10.0)), notes

        y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
        if y is None or y.size < int(sr * 0.5):
            notes.append("Audio shorter than 0.5s; using 92 BPM fallback.")
            return DEFAULT_BPM, _synthetic_beats(DEFAULT_BPM, max(duration_hint, 10.0)), notes

        rms = float(np.sqrt(np.mean(np.square(y))))
        if rms < 1e-4:
            notes.append("Audio appears nearly silent; using 92 BPM fallback.")
            return DEFAULT_BPM, _synthetic_beats(DEFAULT_BPM, max(duration_hint, float(len(y) / sr))), notes

        tempo_raw, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        tempo_arr = np.atleast_1d(tempo_raw)
        bpm = float(tempo_arr[0]) if tempo_arr.size else 0.0
        beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist() if len(beat_frames) else []
        actual_dur = max(duration_hint, float(len(y) / sr))

        if not np.isfinite(bpm) or bpm < 40.0 or bpm > 220.0:
            notes.append(f"Detected tempo ({bpm:.1f} BPM) out of typical range; using 92 BPM fallback.")
            bpm = DEFAULT_BPM
            beat_times = _synthetic_beats(bpm, actual_dur)
        elif len(beat_times) < 2:
            notes.append("Fewer than 2 transient beats detected; generated uniform grid from detected BPM.")
            beat_times = _synthetic_beats(bpm, actual_dur)

        return round(bpm, 2), [round(float(t), 3) for t in beat_times], notes


def extract_palette(
    video_path: str | Path,
    duration_sec: float,
    *,
    num_frames: int = 5,
    colors: int = 6,
) -> tuple[dict[str, Any], list[str]]:
    """Extract 4-5 evenly spaced keyframes, quantize a 160x90 strip, and pick palette hexes."""
    notes: list[str] = []
    fallback_palette = {
        "background_hex": DEFAULT_BG_HEX,
        "primary_accent_hex": DEFAULT_PRIMARY_ACCENT,
        "secondary_accent_hex": DEFAULT_SECONDARY_ACCENT,
        "all_hexes": [DEFAULT_BG_HEX, DEFAULT_PRIMARY_ACCENT, DEFAULT_SECONDARY_ACCENT],
    }
    if duration_sec <= 0.1:
        notes.append("Video too short for palette extraction; using default marigold gold palette.")
        return fallback_palette, notes

    ffmpeg = get_ffmpeg_path()
    count = max(1, min(num_frames, 5))
    timestamps = [
        round(duration_sec * (i + 0.5) / count, 3)
        for i in range(count)
    ]

    frames: list[Image.Image] = []
    with tempfile.TemporaryDirectory(prefix="autoreel_pal_") as tmp:
        for idx, ts in enumerate(timestamps):
            frame_file = Path(tmp) / f"f_{idx}.png"
            cmd = [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                "scale=160:90:force_original_aspect_ratio=increase,crop=160:90",
                str(frame_file),
            ]
            res = run_subprocess(cmd, check=False, timeout=30.0)
            if res.returncode == 0 and frame_file.exists():
                with Image.open(frame_file) as im:
                    frames.append(im.convert("RGB").copy())

    if not frames:
        notes.append("No keyframes extracted for palette; using default palette.")
        return fallback_palette, notes

    strip = Image.new("RGB", (160 * len(frames), 90))
    for i, im in enumerate(frames):
        strip.paste(im, (i * 160, 0))

    quantized = strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    raw_palette = quantized.getpalette() or []
    color_counts = quantized.getcolors(maxcolors=max(256, colors * 2)) or []
    color_counts.sort(key=lambda item: item[0], reverse=True)

    swatches: list[tuple[int, int, int]] = []
    for _, pal_idx in color_counts:
        base = pal_idx * 3
        if base + 2 < len(raw_palette):
            swatches.append((raw_palette[base], raw_palette[base + 1], raw_palette[base + 2]))

    if not swatches:
        return fallback_palette, notes

    all_hexes = [rgb_to_hex(rgb) for rgb in swatches]

    # Darkest reasonable swatch for background
    bg_rgb = min(swatches, key=color_luminance)
    bg_hex = rgb_to_hex(bg_rgb) if color_luminance(bg_rgb) <= 0.45 else DEFAULT_BG_HEX

    # Most vibrant non-extreme swatch for primary accent
    def _accent_score(rgb: tuple[int, int, int]) -> float:
        lum = color_luminance(rgb)
        sat = color_saturation(rgb)
        # Penalize near-black and near-white swatches
        lum_weight = 1.0 - min(1.0, abs(lum - 0.55) / 0.55)
        return sat * 0.78 + lum_weight * 0.22

    ranked_accents = sorted(swatches, key=_accent_score, reverse=True)
    primary_rgb = ranked_accents[0]
    if color_saturation(primary_rgb) < 0.18:
        primary_hex = DEFAULT_PRIMARY_ACCENT
        notes.append("Reference palette was low-saturation; using #F5B731 marigold gold accent.")
    else:
        primary_hex = rgb_to_hex(primary_rgb)

    secondary_hex = DEFAULT_SECONDARY_ACCENT
    for candidate in ranked_accents[1:]:
        cand_hex = rgb_to_hex(candidate)
        dist = sum(abs(a - b) for a, b in zip(candidate, primary_rgb))
        if cand_hex != primary_hex and cand_hex != bg_hex and dist >= 95 and color_saturation(candidate) >= 0.14:
            secondary_hex = cand_hex
            break

    return {
        "background_hex": bg_hex,
        "primary_accent_hex": primary_hex,
        "secondary_accent_hex": secondary_hex,
        "all_hexes": all_hexes,
    }, notes


def detect_scene_cuts(
    video_path: str | Path,
    duration_sec: float,
    *,
    threshold: float = 0.35,
) -> tuple[list[float], float]:
    """Detect approximate shot cuts via FFmpeg select='gt(scene,0.35)',showinfo."""
    if duration_sec <= 0.2:
        return [], DEFAULT_AVG_SHOT_SEC

    ffmpeg = get_ffmpeg_path()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-i",
        str(video_path),
        "-t",
        "180",
        "-vf",
        f"scale=320:-2,select='gt(scene,{threshold:.2f})',showinfo",
        "-an",
        "-f",
        "null",
        "-",
    ]
    res = run_subprocess(cmd, check=False, timeout=90.0)
    cuts: list[float] = []
    for match in _PTS_TIME_RE.finditer(res.stderr or ""):
        t = round(float(match.group(1)), 3)
        if not cuts or (t - cuts[-1]) >= 0.25:
            cuts.append(t)

    shot_count = len(cuts) + 1
    avg_shot = round(max(0.4, min(duration_sec, duration_sec / shot_count)), 3)
    return cuts, avg_shot


def analyze_reference(
    media_path: str | Path | None,
    *,
    target_duration: float = 15.0,
    resolution: tuple[int, int] = (1080, 1920),
    scene_threshold: float = 0.35,
) -> dict[str, Any]:
    """Analyze a reference reel (video) or background music track (audio) into a style blueprint."""
    if not media_path:
        return default_style_blueprint(target_duration=target_duration, resolution=resolution)

    path = Path(media_path).resolve()
    if not path.is_file():
        return default_style_blueprint(
            target_duration=target_duration,
            resolution=resolution,
            reason=f"Reference file not found ({path.name}); using defaults.",
        )

    info = probe_asset(path, target_resolution=resolution, compute_blur=False)
    duration = float(info.get("duration") or target_duration or 15.0)
    media_type = info["media_type"]
    notes: list[str] = []

    if info.get("has_audio") or media_type == "audio":
        bpm, beat_times, beat_notes = extract_beats_and_bpm(path, duration_hint=duration)
        notes.extend(beat_notes)
    else:
        bpm = DEFAULT_BPM
        beat_times = _synthetic_beats(bpm, duration)
        notes.append("Reference video has no audio track; using 92 BPM beat grid.")

    if media_type == "video":
        palette, pal_notes = extract_palette(path, duration)
        notes.extend(pal_notes)
        scene_cuts, avg_shot = detect_scene_cuts(path, duration, threshold=scene_threshold)
    else:
        palette = {
            "background_hex": DEFAULT_BG_HEX,
            "primary_accent_hex": DEFAULT_PRIMARY_ACCENT,
            "secondary_accent_hex": DEFAULT_SECONDARY_ACCENT,
            "all_hexes": [DEFAULT_BG_HEX, "#1E293B", DEFAULT_PRIMARY_ACCENT, DEFAULT_SECONDARY_ACCENT],
        }
        scene_cuts = []
        avg_shot = DEFAULT_AVG_SHOT_SEC
        notes.append("Audio-only reference provided; using default color palette and 2.5s shot cadence.")

    return {
        "source_filename": path.name,
        "duration_sec": round(duration, 3),
        "bpm": bpm,
        "beat_times": beat_times,
        "scene_cuts": scene_cuts,
        "avg_shot_duration_sec": avg_shot,
        "palette": palette,
        "safe_zone": safe_zone_for_resolution(resolution[0], resolution[1]),
        "used_fallback": False,
        "notes": notes,
    }


def blueprint_to_json(blueprint: dict[str, Any]) -> str:
    """Serialize a style blueprint cleanly as formatted JSON."""
    return json.dumps(blueprint, indent=2)
