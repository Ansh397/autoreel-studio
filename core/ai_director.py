"""AI Story Director: deep media ingestion, defect guard, and Edit Plan JSON generator."""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image

from core import (
    DEFAULT_AVG_SHOT_SEC,
    DEFAULT_PRIMARY_ACCENT,
    clamp,
    get_ffmpeg_path,
    run_subprocess,
)
from core.caption_engine import _suggest_highlight_word
from core.probe import probe_asset

try:
    import cv2  # type: ignore

    _HAS_CV2 = True
except ImportError:
    cv2 = None
    _HAS_CV2 = False

try:
    import soundfile as sf  # type: ignore

    _HAS_SF = True
except ImportError:
    sf = None
    _HAS_SF = False

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}(?:st|nd|rd|th)?\s+"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?,?\s+\d{4}"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"
    r"|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)


def _humanize_stem(filename: str) -> str:
    """Turn a filename like 'a1b2c3d4_vaccination_drive_day1.mp4' into 'Vaccination Drive Day1'."""
    stem = Path(filename).stem
    # Strip leading 8-char upload hash prefix added by session cache
    stem = re.sub(r"^[0-9a-f]{8}_", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"[_\-\.]+", " ", stem)
    stem = re.sub(r"\s+", " ", stem).strip()
    if not stem:
        return "Project Media"
    return stem.title()


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    fenced = _JSON_FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last > first:
        parsed = json.loads(text[first : last + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("AI model did not return a valid JSON object.")


def _merge_ranges(ranges: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    if not ranges:
        return []
    ordered = sorted((float(s), float(e)) for s, e in ranges if float(e) > float(s))
    if not ordered:
        return []
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe + 0.15:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _subtract_ranges(
    total_duration: float,
    bad_ranges: Sequence[tuple[float, float]],
    min_clean_sec: float = 0.6,
) -> list[tuple[float, float]]:
    merged_bad = _merge_ranges([(clamp(s, 0.0, total_duration), clamp(e, 0.0, total_duration)) for s, e in bad_ranges])
    clean: list[tuple[float, float]] = []
    cursor = 0.0
    for bs, be in merged_bad:
        if bs - cursor >= min_clean_sec:
            clean.append((round(cursor, 2), round(bs, 2)))
        cursor = max(cursor, be)
    if total_duration - cursor >= min_clean_sec:
        clean.append((round(cursor, 2), round(total_duration, 2)))
    return clean


def extract_video_keyframes(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    duration: float,
    count: int = 3,
    width: int = 360,
) -> list[str]:
    """Extract evenly spaced JPEG keyframes from a video for visual inspection and UI strips."""
    ffmpeg = get_ffmpeg_path()
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(video_path).stem)[:32]
    safe_dur = max(0.2, float(duration))
    positions = [0.2, 0.5, 0.8] if count == 3 else [(i + 0.5) / max(1, count) for i in range(count)]
    paths: list[str] = []

    for idx, frac in enumerate(positions):
        ts = round(clamp(safe_dur * frac, 0.0, max(0.0, safe_dur - 0.05)), 3)
        out_jpg = dest / f"{stem}_kf_{idx}.jpg"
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
            f"scale={width}:-2:force_original_aspect_ratio=decrease",
            "-q:v",
            "4",
            str(out_jpg),
        ]
        res = run_subprocess(cmd, check=False, timeout=25.0)
        if res.returncode == 0 and out_jpg.exists() and out_jpg.stat().st_size > 200:
            paths.append(str(out_jpg))
    return paths


def make_photo_thumbnail(
    photo_path: str | Path,
    out_dir: str | Path,
    *,
    max_side: int = 480,
) -> str | None:
    """Create a resized JPEG thumbnail from an uploaded photo."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(photo_path).stem)[:32]
    out_jpg = dest / f"{stem}_thumb.jpg"
    try:
        with Image.open(photo_path) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            rgb.save(out_jpg, format="JPEG", quality=82)
        return str(out_jpg)
    except Exception:
        return None


def compute_audio_rms_map(
    media_path: str | Path,
    *,
    bin_sec: float = 1.0,
    max_duration_sec: float = 180.0,
) -> list[dict[str, float]]:
    """Compute a lightweight 1s-binned RMS energy profile for audio/video with audio."""
    ffmpeg = get_ffmpeg_path()
    tmp_dir = Path(media_path).parent
    wav_tmp = tmp_dir / f"._rms_{abs(hash(str(media_path))) % 100000}.wav"
    try:
        res = run_subprocess(
            [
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
                "8000",
                "-t",
                f"{max_duration_sec:.1f}",
                "-f",
                "wav",
                str(wav_tmp),
            ],
            check=False,
            timeout=60.0,
        )
        if res.returncode != 0 or not wav_tmp.exists() or wav_tmp.stat().st_size < 100:
            return []

        if _HAS_SF and sf is not None:
            samples, sr = sf.read(str(wav_tmp), dtype="float32", always_2d=False)
        else:
            import wave

            with wave.open(str(wav_tmp), "rb") as wf:
                sr = wf.getframerate()
                raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
                samples = raw.astype(np.float32) / 32768.0

        if samples.size == 0:
            return []
        step = max(1, int(round(sr * bin_sec)))
        bins: list[dict[str, float]] = []
        for idx in range(0, samples.size, step):
            chunk = samples[idx : idx + step]
            rms = float(np.sqrt(np.mean(np.square(chunk))))
            bins.append({
                "start": round(idx / sr, 2),
                "end": round(min(samples.size, idx + step) / sr, 2),
                "rms": round(rms, 4),
            })
        return bins
    except Exception:
        return []
    finally:
        try:
            wav_tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _detect_silence_ranges(
    media_path: str | Path,
    duration: float,
    *,
    noise_db: float = -42.0,
    min_dur: float = 0.6,
) -> list[tuple[float, float]]:
    ffmpeg = get_ffmpeg_path()
    res = run_subprocess(
        [
            ffmpeg,
            "-hide_banner",
            "-i",
            str(media_path),
            "-vn",
            "-af",
            f"silencedetect=noise={noise_db:.0f}dB:d={min_dur:.2f}",
            "-f",
            "null",
            "-",
        ],
        check=False,
        timeout=60.0,
    )
    stderr = res.stderr or ""
    starts = [float(m.group(1)) for m in _SILENCE_START_RE.finditer(stderr)]
    ends = [float(m.group(1)) for m in _SILENCE_END_RE.finditer(stderr)]
    ranges: list[tuple[float, float]] = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else duration
        if e > s:
            ranges.append((round(s, 2), round(e, 2)))
    return ranges


def scan_video_defects(
    video_path: str | Path,
    meta: dict[str, Any],
    *,
    dark_threshold: float = 24.0,
    blur_threshold: float = 35.0,
    max_samples: int = 40,
) -> dict[str, Any]:
    """Scan a video for dark/lens-block frames, blurry segments, and dead-air trims."""
    duration = float(meta.get("duration") or 0.0)
    defects: list[dict[str, Any]] = []
    bad_visual_ranges: list[tuple[float, float]] = []

    if _HAS_CV2 and cv2 is not None and duration > 0.4:
        cap = cv2.VideoCapture(str(video_path))
        try:
            if cap.isOpened():
                fps = float(cap.get(cv2.CAP_PROP_FPS) or meta.get("fps") or 30.0)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max(1, round(duration * fps)))
                n_samples = min(max_samples, max(6, int(round(duration * 2))))
                step_sec = duration / float(n_samples)
                half_win = step_sec * 0.55

                for i in range(n_samples):
                    ts = min(max(0.0, duration - 0.05), (i + 0.5) * step_sec)
                    frame_idx = min(max(0, total_frames - 1), int(round(ts * fps)))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ok, frame = cap.read()
                    if not ok or frame is None or frame.size == 0:
                        continue
                    h, w = frame.shape[:2]
                    if w > 320:
                        scale = 320.0 / float(w)
                        frame = cv2.resize(frame, (320, max(2, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    brightness = float(np.mean(gray))
                    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

                    if brightness < dark_threshold:
                        s, e = max(0.0, ts - half_win), min(duration, ts + half_win)
                        bad_visual_ranges.append((s, e))
                        defects.append({
                            "type": "dark_or_lens_block",
                            "start": round(s, 2),
                            "end": round(e, 2),
                            "metric": round(brightness, 1),
                            "detail": f"Very dark frame (mean luma {brightness:.1f}/255 — possible lens block)",
                        })
                    elif lap_var < blur_threshold:
                        s, e = max(0.0, ts - half_win), min(duration, ts + half_win)
                        bad_visual_ranges.append((s, e))
                        defects.append({
                            "type": "blur_or_shake",
                            "start": round(s, 2),
                            "end": round(e, 2),
                            "metric": round(lap_var, 1),
                            "detail": f"Low sharpness (Laplacian var {lap_var:.1f})",
                        })
        finally:
            cap.release()

    # Check leading/trailing silence dead-air
    silence_ranges: list[tuple[float, float]] = []
    if meta.get("has_audio") and duration > 0.6:
        silence_ranges = _detect_silence_ranges(video_path, duration)
        for s, e in silence_ranges:
            if s <= 0.35 or e >= duration - 0.35:
                defects.append({
                    "type": "dead_air_silence",
                    "start": round(s, 2),
                    "end": round(e, 2),
                    "metric": round(e - s, 2),
                    "detail": f"Edge silence / dead-air ({e - s:.2f}s)",
                })

    if meta.get("rotation") in {90, 270}:
        defects.append({
            "type": "rotation_metadata",
            "start": 0.0,
            "end": round(duration, 2),
            "metric": float(meta["rotation"]),
            "detail": f"Smartphone rotation metadata ({meta['rotation']}°) — auto-oriented upright",
        })

    # Merge leading/trailing silence + visual defects to compute best continuous trim window
    edge_bad = list(bad_visual_ranges)
    for s, e in silence_ranges:
        if s <= 0.35 and e < duration * 0.45:
            edge_bad.append((s, e))
        elif e >= duration - 0.35 and s > duration * 0.55:
            edge_bad.append((s, e))

    clean_windows = _subtract_ranges(duration, edge_bad, min_clean_sec=min(1.0, max(0.4, duration * 0.25)))
    if clean_windows:
        best_start, best_end = max(clean_windows, key=lambda pair: pair[1] - pair[0])
    else:
        best_start, best_end = 0.0, round(duration, 2)

    return {
        "defects": defects,
        "clean_windows": clean_windows,
        "bad_ranges": [(round(s, 2), round(e, 2)) for s, e in _merge_ranges(bad_visual_ranges)],
        "silence_ranges": silence_ranges,
        "recommended_trim": [round(best_start, 2), round(best_end, 2)],
    }


def inspect_media_deep(
    *,
    video_paths: Sequence[str | Path],
    photo_paths: Sequence[str | Path],
    music_path: str | Path | None,
    voice_path: str | Path | None,
    inspection_dir: str | Path,
    target_resolution: tuple[int, int] = (1080, 1920),
    role_overrides: dict[str, str] | None = None,
    whisper_model: Any = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Perform content-first pre-plan ingestion across all uploaded media files."""
    report = progress_cb or (lambda _f, _m: None)
    dest = Path(inspection_dir)
    dest.mkdir(parents=True, exist_ok=True)
    roles = role_overrides or {}

    videos_info: list[dict[str, Any]] = []
    photos_info: list[dict[str, Any]] = []
    audio_info: dict[str, Any] = {"music": None, "voice": None}

    total_steps = max(1, len(video_paths) + len(photo_paths) + int(bool(music_path)) + int(bool(voice_path)))
    done = 0

    for vp in video_paths:
        p = Path(vp)
        report(done / total_steps * 0.8, f"Inspecting video: {p.name}")
        meta = probe_asset(p, target_resolution=target_resolution, compute_blur=True)
        keyframes = extract_video_keyframes(p, dest / "keyframes", duration=float(meta.get("duration") or 1.0), count=3)
        defect_report = scan_video_defects(p, meta)
        rms_map = compute_audio_rms_map(p) if meta.get("has_audio") else []
        transcript_segments: list[dict[str, Any]] = []

        role = roles.get(p.name) or roles.get(str(p)) or "auto"
        if whisper_model is not None and meta.get("has_audio") and role in {"aroll", "auto"}:
            report(done / total_steps * 0.8 + 0.02, f"Transcribing {p.name} (faster-whisper CPU int8)…")
            try:
                segs, _ = whisper_model.transcribe(str(p), vad_filter=True, beam_size=1)
                for seg in segs:
                    txt = re.sub(r"\s+", " ", (seg.text or "").strip())
                    if txt:
                        transcript_segments.append({
                            "start": round(float(seg.start), 2),
                            "end": round(float(seg.end), 2),
                            "text": txt,
                        })
            except Exception:
                pass

        videos_info.append({
            "filename": p.name,
            "path": str(p),
            "role": role,
            "probe": meta,
            "keyframes": keyframes,
            "defect_report": defect_report,
            "rms_map": rms_map,
            "mean_rms": round(float(np.mean([b["rms"] for b in rms_map])), 4) if rms_map else 0.0,
            "transcript_segments": transcript_segments,
            "transcript_text": " ".join(s["text"] for s in transcript_segments).strip(),
        })
        done += 1

    for pp in photo_paths:
        p = Path(pp)
        report(done / total_steps * 0.8, f"Inspecting photo: {p.name}")
        meta = probe_asset(p, target_resolution=target_resolution, compute_blur=True)
        thumb = make_photo_thumbnail(p, dest / "thumbs")
        photos_info.append({
            "filename": p.name,
            "path": str(p),
            "probe": meta,
            "thumbnail": thumb,
        })
        done += 1

    if music_path and Path(music_path).is_file():
        mp = Path(music_path)
        report(done / total_steps * 0.8, f"Inspecting music bed: {mp.name}")
        audio_info["music"] = {
            "filename": mp.name,
            "path": str(mp),
            "probe": probe_asset(mp, target_resolution=target_resolution, compute_blur=False),
            "rms_map": compute_audio_rms_map(mp),
        }
        done += 1

    if voice_path and Path(voice_path).is_file():
        vp = Path(voice_path)
        report(done / total_steps * 0.8, f"Inspecting voiceover: {vp.name}")
        t_segs: list[dict[str, Any]] = []
        if whisper_model is not None:
            try:
                segs, _ = whisper_model.transcribe(str(vp), vad_filter=True, beam_size=1)
                for seg in segs:
                    txt = re.sub(r"\s+", " ", (seg.text or "").strip())
                    if txt:
                        t_segs.append({
                            "start": round(float(seg.start), 2),
                            "end": round(float(seg.end), 2),
                            "text": txt,
                        })
            except Exception:
                pass
        audio_info["voice"] = {
            "filename": vp.name,
            "path": str(vp),
            "probe": probe_asset(vp, target_resolution=target_resolution, compute_blur=False),
            "rms_map": compute_audio_rms_map(vp),
            "transcript_segments": t_segs,
            "transcript_text": " ".join(s["text"] for s in t_segs).strip(),
        }
        done += 1

    report(0.85, "Media inspection & defect scan complete.")
    return {
        "videos": videos_info,
        "photos": photos_info,
        "audio": audio_info,
    }


def _select_primary_speaker_video(videos: list[dict[str, Any]]) -> dict[str, Any] | None:
    active = [v for v in videos if v.get("role") != "skip"]
    if not active:
        return None
    explicit_aroll = [v for v in active if v.get("role") == "aroll"]
    if explicit_aroll:
        return max(explicit_aroll, key=lambda v: (bool(v["probe"].get("has_audio")), len(v["transcript_text"]), float(v["probe"].get("duration") or 0.0)))
    with_audio = [v for v in active if v["probe"].get("has_audio")]
    if with_audio:
        return max(with_audio, key=lambda v: (len(v["transcript_text"]), v.get("mean_rms", 0.0), float(v["probe"].get("duration") or 0.0)))
    return max(active, key=lambda v: float(v["probe"].get("duration") or 0.0))


def _extract_factual_title_parts(
    *,
    user_context: str,
    primary_video: dict[str, Any] | None,
    all_videos: list[dict[str, Any]],
    photos: list[dict[str, Any]],
    voice_info: dict[str, Any] | None,
) -> dict[str, str]:
    context = (user_context or "").strip()
    transcript = (
        (voice_info or {}).get("transcript_text")
        or (primary_video or {}).get("transcript_text")
        or ""
    ).strip()
    combined = f"{context} {transcript}".strip()

    date_match = _DATE_RE.search(combined)
    event_date_loc = date_match.group(0) if date_match else ""

    # Derive headline strictly from context note, transcript, or actual uploaded filenames
    if context:
        words = [w for w in re.split(r"\s+", context) if w]
        project_title = " ".join(words[:7]).strip(" .,-:")
        hook_headline = " ".join(words[:6]).strip(" .,-:")
        hook_subline = " ".join(words[6:14]).strip(" .,-:") if len(words) > 6 else (event_date_loc or (f"{len(all_videos)} video clip(s), {len(photos)} photo(s)" if photos else f"{len(all_videos)} clip edit"))
    elif transcript:
        first_sent = re.split(r"[.!?\n]", transcript)[0].strip()
        words = first_sent.split()
        project_title = " ".join(words[:6]).strip(" ,;:-") or _humanize_stem(primary_video["filename"] if primary_video else "Edit")
        hook_headline = project_title
        hook_subline = " ".join(words[6:13]).strip(" ,;:-") or event_date_loc or f"From {Path(primary_video['filename']).stem if primary_video else 'uploaded media'}"
    else:
        src_name = (
            (primary_video or {}).get("filename")
            or (all_videos[0]["filename"] if all_videos else None)
            or (photos[0]["filename"] if photos else "Uploaded_Media")
        )
        human = _humanize_stem(src_name)
        project_title = human
        hook_headline = human
        clip_summary = []
        if all_videos:
            clip_summary.append(f"{len(all_videos)} clip{'s' if len(all_videos) != 1 else ''}")
        if photos:
            clip_summary.append(f"{len(photos)} photo{'s' if len(photos) != 1 else ''}")
        hook_subline = event_date_loc or (", ".join(clip_summary) if clip_summary else "")

    outro_headline = project_title
    outro_subline = event_date_loc if event_date_loc else (hook_subline if hook_subline != outro_headline else "")
    credits_line = ""
    return {
        "project_title": project_title,
        "event_date_location": event_date_loc,
        "hook_headline": hook_headline,
        "hook_subline": hook_subline,
        "outro_headline": outro_headline,
        "outro_subline": outro_subline,
        "credits_line": credits_line,
    }


def _build_deterministic_fallback_plan(
    inspection: dict[str, Any],
    *,
    style_blueprint: dict[str, Any] | None = None,
    target_duration: float = 30.0,
    logo_filename: str | None = None,
    user_context: str = "",
    duck_volume: float = 0.12,
    swell_volume: float = 0.65,
    lpf_hz: int = 1400,
) -> dict[str, Any]:
    """Build a valid Phase 2 JSON Edit Plan deterministically without any LLM key."""
    videos = [v for v in inspection.get("videos", []) if v.get("role") != "skip"]
    photos = list(inspection.get("photos", []))
    music_info = (inspection.get("audio") or {}).get("music")
    voice_info = (inspection.get("audio") or {}).get("voice")

    primary = _select_primary_speaker_video(videos)
    brolls = [v for v in videos if primary is None or v["filename"] != primary["filename"]]
    titles = _extract_factual_title_parts(
        user_context=user_context,
        primary_video=primary,
        all_videos=videos,
        photos=photos,
        voice_info=voice_info,
    )

    # Pick real uploaded backdrop media for Act 1 hook & Act 3 outro
    bg_media = None
    if photos:
        bg_media = max(photos, key=lambda p: float(p["probe"].get("blur_score") or 0.0))["filename"]
    elif primary:
        bg_media = primary["filename"]
    elif videos:
        bg_media = videos[0]["filename"]

    target_dur = max(6.0, float(target_duration))
    hook_dur = 2.5 if target_dur >= 10.0 else 1.8
    outro_dur = 2.5 if target_dur >= 10.0 else 1.8
    collage_dur = min(5.0, max(2.0, round(target_dur * 0.18, 1))) if (photos and videos) else 0.0
    act2_budget = max(2.0, round(target_dur - hook_dur - collage_dur - outro_dur, 2))

    # Master audio spine: dedicated voiceover OR primary A-roll speaker video
    spine_source = None
    spine_start = 0.0
    spine_end = act2_budget
    speed_factor = 1.0

    if voice_info:
        spine_source = voice_info["filename"]
        v_dur = float(voice_info["probe"].get("duration") or act2_budget)
        spine_start = 0.0
        spine_end = round(v_dur, 2)
        if v_dur > 0.5:
            speed_factor = round(clamp(v_dur / act2_budget, 0.85, 1.35), 2)
    elif primary:
        spine_source = primary["filename"]
        rec_s, rec_e = primary["defect_report"]["recommended_trim"]
        clip_dur = float(primary["probe"].get("duration") or act2_budget)
        spine_start = round(clamp(rec_s, 0.0, max(0.0, clip_dur - 0.5)), 2)
        spine_end = round(clamp(rec_e, spine_start + 0.5, clip_dur), 2)
        trimmed_len = spine_end - spine_start
        if trimmed_len > 0.5:
            speed_factor = round(clamp(trimmed_len / act2_budget, 0.85, 1.35), 2)

    timeline_segments: list[dict[str, Any]] = []
    if bg_media:
        timeline_segments.append({
            "act": 1,
            "type": "hook_title",
            "bg_media": bg_media,
            "duration": round(hook_dur, 2),
        })

    if collage_dur > 0.0 and photos:
        timeline_segments.append({
            "act": 1,
            "type": "beat_collage",
            "media_list": [p["filename"] for p in photos[:6]],
            "duration": round(collage_dur, 2),
        })

    # Act 2 visual schedule: intercut A-roll with muted B-roll cutaways using clean trims!
    if primary and brolls:
        p_s, p_e = primary["defect_report"]["recommended_trim"]
        p_dur = max(1.0, p_e - p_s)
        total_visual = len(brolls) + 2  # A -> B -> A ...
        slot_dur = act2_budget / total_visual
        a_badge = _humanize_stem(primary["filename"]).upper()[:26]

        cursor = p_s
        for idx, broll in enumerate(brolls):
            # A-roll chunk
            a_end = min(p_e, cursor + slot_dur)
            if a_end - cursor >= 0.6:
                timeline_segments.append({
                    "act": 2,
                    "type": "aroll",
                    "file": primary["filename"],
                    "start": round(cursor, 2),
                    "end": round(a_end, 2),
                    "badge": a_badge,
                })
                cursor = a_end

            # Muted B-roll cutaway strictly within its defect-free trim
            br_s, br_e = broll["defect_report"]["recommended_trim"]
            br_clip_end = min(br_e, br_s + max(1.0, min(slot_dur * 1.1, br_e - br_s)))
            if br_clip_end - br_s >= 0.5:
                timeline_segments.append({
                    "act": 2,
                    "type": "broll_muted",
                    "file": broll["filename"],
                    "start": round(br_s, 2),
                    "end": round(br_clip_end, 2),
                    "badge": _humanize_stem(broll["filename"]).upper()[:26],
                })

        # Closing A-roll chunk
        if p_e - cursor >= 0.6:
            timeline_segments.append({
                "act": 2,
                "type": "aroll",
                "file": primary["filename"],
                "start": round(cursor, 2),
                "end": round(p_e, 2),
                "badge": a_badge,
            })
    elif primary:
        p_s, p_e = primary["defect_report"]["recommended_trim"]
        timeline_segments.append({
            "act": 2,
            "type": "aroll",
            "file": primary["filename"],
            "start": round(p_s, 2),
            "end": round(p_e, 2),
            "badge": _humanize_stem(primary["filename"]).upper()[:26],
        })
    elif photos:
        per = max(1.5, act2_budget / len(photos))
        for p in photos:
            timeline_segments.append({
                "act": 2,
                "type": "photo",
                "file": p["filename"],
                "duration": round(per, 2),
                "badge": _humanize_stem(p["filename"]).upper()[:26],
            })

    outro_bg = (photos[-1]["filename"] if photos else bg_media)
    outro_seg: dict[str, Any] = {
        "act": 3,
        "type": "outro_card",
        "duration": round(outro_dur, 2),
    }
    if logo_filename:
        outro_seg["logo"] = logo_filename
    if outro_bg:
        outro_seg["bg_media"] = outro_bg
    timeline_segments.append(outro_seg)

    # Shift transcript captions to Act 2 timeline offset (accounting for spine trim + speed)
    captions: list[dict[str, Any]] = []
    act2_start_offset = hook_dur + collage_dur
    src_transcript = (voice_info or {}).get("transcript_segments") or (primary or {}).get("transcript_segments") or []
    for seg in src_transcript:
        raw_s = float(seg["start"])
        raw_e = float(seg["end"])
        if raw_e <= spine_start or raw_s >= spine_end:
            continue
        rel_s = max(0.0, raw_s - spine_start) / max(0.25, speed_factor)
        rel_e = min(spine_end - spine_start, raw_e - spine_start) / max(0.25, speed_factor)
        out_s = round(act2_start_offset + rel_s, 2)
        out_e = round(min(target_dur - outro_dur, act2_start_offset + rel_e), 2)
        if out_e - out_s >= 0.35:
            txt = seg["text"].strip()
            captions.append({
                "start": out_s,
                "end": out_e,
                "text": txt,
                "highlight": _suggest_highlight_word(txt),
            })

    return {
        "project_title": titles["project_title"],
        "event_date_location": titles["event_date_location"],
        "hook_headline": titles["hook_headline"],
        "hook_subline": titles["hook_subline"],
        "outro_headline": titles["outro_headline"],
        "outro_subline": titles["outro_subline"],
        "credits_line": titles["credits_line"],
        "master_audio_spine": {
            "source_file": spine_source,
            "trim_start": spine_start,
            "trim_end": spine_end,
            "speed_factor": speed_factor,
            "music_file": music_info["filename"] if music_info else None,
            "music_duck_volume": round(clamp(duck_volume, 0.05, 0.40), 2),
            "music_swell_volume": round(clamp(swell_volume, 0.25, 0.95), 2),
            "lpf_hz": int(clamp(lpf_hz, 400, 12000)),
        },
        "timeline_segments": timeline_segments,
        "captions": captions,
        "references_used": list((style_blueprint or {}).get("references_used") or []),
    }


def _build_director_prompt(
    inspection: dict[str, Any],
    *,
    style_blueprint: dict[str, Any] | None,
    target_duration: float,
    logo_filename: str | None,
    user_context: str,
    duck_volume: float,
    swell_volume: float,
    lpf_hz: int,
) -> str:
    compact_videos = [
        {
            "filename": v["filename"],
            "role": v["role"],
            "duration": v["probe"].get("duration"),
            "resolution": f"{v['probe'].get('display_width')}x{v['probe'].get('display_height')}",
            "rotation": v["probe"].get("rotation"),
            "has_audio": v["probe"].get("has_audio"),
            "blur_score": v["probe"].get("blur_score"),
            "mean_rms": v.get("mean_rms"),
            "recommended_trim": v["defect_report"]["recommended_trim"],
            "bad_ranges": v["defect_report"]["bad_ranges"],
            "defects": [d["detail"] for d in v["defect_report"]["defects"][:6]],
            "transcript_segments": v["transcript_segments"][:25],
        }
        for v in inspection.get("videos", [])
        if v.get("role") != "skip"
    ]
    compact_photos = [
        {
            "filename": p["filename"],
            "resolution": f"{p['probe'].get('display_width')}x{p['probe'].get('display_height')}",
            "blur_score": p["probe"].get("blur_score"),
        }
        for p in inspection.get("photos", [])
    ]
    audio_info = inspection.get("audio") or {}
    payload = {
        "user_context": user_context,
        "target_duration_sec": target_duration,
        "logo_filename": logo_filename,
        "reference_style": {
            "bpm": (style_blueprint or {}).get("bpm", 92.0),
            "avg_shot_duration_sec": (style_blueprint or {}).get("avg_shot_duration_sec", DEFAULT_AVG_SHOT_SEC),
            "blend_mode": (style_blueprint or {}).get("blend_mode", "default"),
            "background_hex": ((style_blueprint or {}).get("palette") or {}).get("background_hex", "#0F172A"),
            "primary_accent_hex": ((style_blueprint or {}).get("palette") or {}).get("primary_accent_hex", DEFAULT_PRIMARY_ACCENT),
            "secondary_accent_hex": ((style_blueprint or {}).get("palette") or {}).get("secondary_accent_hex", "#38BDF8"),
            "references_used": [
                {
                    "filename": r.get("filename"),
                    "bpm": r.get("bpm"),
                    "avg_shot_duration_sec": r.get("avg_shot_duration_sec"),
                    "palette": {
                        "background_hex": (r.get("palette") or {}).get("background_hex"),
                        "primary_accent_hex": (r.get("palette") or {}).get("primary_accent_hex"),
                        "secondary_accent_hex": (r.get("palette") or {}).get("secondary_accent_hex"),
                    },
                }
                for r in ((style_blueprint or {}).get("references_used") or [])
            ],
        },
        "videos": compact_videos,
        "photos": compact_photos,
        "music_file": (audio_info.get("music") or {}).get("filename"),
        "voiceover_file": (audio_info.get("voice") or {}).get("filename"),
        "voiceover_transcript": (audio_info.get("voice") or {}).get("transcript_segments", [])[:25],
        "audio_defaults": {
            "music_duck_volume": duck_volume,
            "music_swell_volume": swell_volume,
            "lpf_hz": lpf_hz,
        },
    }

    return (
        "You are an expert short-form documentary video editor (AI Story Director). "
        "Inspect all uploaded media metadata, transcripts, defect ranges, and attached keyframes/thumbnails. "
        "Return ONLY a strict JSON Edit Plan matching this exact schema:\n"
        "{\n"
        '  "project_title": "factual title derived from uploaded media/transcript/banners",\n'
        '  "event_date_location": "date/location from transcript/banners or empty string",\n'
        '  "hook_headline": "short crisp headline derived from real content",\n'
        '  "hook_subline": "short 5-8 word factual summary",\n'
        '  "outro_headline": "organization/brand/subject name from content",\n'
        '  "outro_subline": "event takeaway or date/location",\n'
        '  "credits_line": "sponsors/collaborators mentioned in speech/banners or empty string",\n'
        '  "master_audio_spine": {\n'
        '    "source_file": "exact filename of primary speaker video or voiceover",\n'
        '    "trim_start": 0.0,\n'
        '    "trim_end": 20.0,\n'
        '    "speed_factor": 1.0,\n'
        '    "music_file": "exact filename or null",\n'
        '    "music_duck_volume": 0.12,\n'
        '    "music_swell_volume": 0.65,\n'
        '    "lpf_hz": 1400\n'
        "  },\n"
        '  "timeline_segments": [\n'
        '    {"act": 1, "type": "hook_title", "bg_media": "exact photo/video filename", "duration": 2.5},\n'
        '    {"act": 1, "type": "beat_collage", "media_list": ["p1.jpg","p2.jpg"], "duration": 4.0},\n'
        '    {"act": 2, "type": "aroll", "file": "speaker.mp4", "start": 1.0, "end": 8.0, "badge": "SHORT UPPERCASE LABEL"},\n'
        '    {"act": 2, "type": "broll_muted", "file": "cutaway.mp4", "start": 0.5, "end": 4.5, "badge": "CUTAWAY LABEL"},\n'
        '    {"act": 3, "type": "outro_card", "logo": "logo.png", "bg_media": "photo.jpg", "duration": 2.5}\n'
        "  ],\n"
        '  "captions": [\n'
        '    {"start": 6.5, "end": 9.0, "text": "Romanized Hinglish/English cue (<=2 lines)", "highlight": "keyword"}\n'
        "  ]\n"
        "}\n"
        "HARD RULES:\n"
        "1. NEVER invent generic stock titles or clichés — ground EVERY word in the uploaded files, keyframes, or transcript.\n"
        "2. Strictly EXCLUDE every bad_ranges timestamp (dark/lens blocks, doorway blur, dead-air silence) via start/end trims.\n"
        "3. Decouple audio spine: keep ONE continuous master_audio_spine source_file for Act 2 and mark all cutaway clips as 'broll_muted'.\n"
        "4. Use ONLY exact filenames listed in the input JSON.\n"
        "5. Keep captions Romanized (Hinglish/English) and accurately aligned to final timeline timestamps.\n"
        f"\nINPUT MEDIA INVENTORY:\n{json.dumps(payload, indent=2)}"
    )


def _collect_visual_samples(inspection: dict[str, Any], max_images: int = 12) -> list[tuple[str, bytes]]:
    samples: list[tuple[str, bytes]] = []
    for v in inspection.get("videos", []):
        if v.get("role") == "skip":
            continue
        for kf in v.get("keyframes", [])[:2]:
            kp = Path(kf)
            if kp.is_file() and len(samples) < max_images:
                samples.append((f"{v['filename']} ({kp.name})", kp.read_bytes()))
    for p in inspection.get("photos", []):
        tp = Path(p["thumbnail"]) if p.get("thumbnail") else None
        if tp and tp.is_file() and len(samples) < max_images:
            samples.append((p["filename"], tp.read_bytes()))
    return samples


def _call_gemini_director(
    prompt: str,
    visual_samples: list[tuple[str, bytes]],
    *,
    api_key: str,
    model: str = "gemini-2.5-flash",
) -> dict[str, Any]:
    from google import genai  # type: ignore
    from google.genai import types  # type: ignore

    client = genai.Client(api_key=api_key)
    contents: list[Any] = [prompt]
    for label, img_bytes in visual_samples:
        contents.append(f"Visual frame from: {label}")
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))

    response = client.models.generate_content(
        model=model or "gemini-2.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.25,
        ),
    )
    return _extract_json_object(response.text or "")


def _call_openai_compat_director(
    prompt: str,
    visual_samples: list[tuple[str, bytes]],
    *,
    api_key: str,
    base_url: str | None = None,
    model: str = "gpt-4o-mini",
) -> dict[str, Any]:
    from openai import OpenAI  # type: ignore

    kwargs: dict[str, Any] = {"api_key": api_key or "ollama"}
    if base_url and base_url.strip():
        kwargs["base_url"] = base_url.strip()
    client = OpenAI(**kwargs)

    # First attempt multimodal messages; retry text-only if endpoint rejects image_url
    user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for label, img_bytes in visual_samples[:8]:
        b64 = base64.b64encode(img_bytes).decode("ascii")
        user_content.append({"type": "text", "text": f"Frame: {label}"})
        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    try:
        resp = client.chat.completions.create(
            model=model or "gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Return strictly valid JSON matching the requested Edit Plan schema."},
                {"role": "user", "content": user_content},
            ],
            response_format={"type": "json_object"},
            temperature=0.25,
        )
    except Exception:
        resp = client.chat.completions.create(
            model=model or "gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Return strictly valid JSON matching the requested Edit Plan schema."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.25,
        )
    content = resp.choices[0].message.content or ""
    return _extract_json_object(content)


def validate_edit_plan(
    plan: dict[str, Any],
    *,
    media_durations: dict[str, float],
    video_names: Sequence[str],
    photo_names: Sequence[str],
    music_name: str | None = None,
    voice_name: str | None = None,
    logo_name: str | None = None,
    fallback_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and sanitize an Edit Plan against Phase 2 schema and real uploaded files."""
    fb = fallback_plan or {}
    valid_visuals = set(video_names) | set(photo_names)
    valid_audio = set(video_names) | ({voice_name} if voice_name else set())

    def _str_field(key: str, default: str = "") -> str:
        val = plan.get(key)
        if val is None:
            return str(fb.get(key) or default)
        return str(val).strip()

    raw_spine = plan.get("master_audio_spine") if isinstance(plan.get("master_audio_spine"), dict) else {}
    fb_spine = fb.get("master_audio_spine") if isinstance(fb.get("master_audio_spine"), dict) else {}

    spine_src = raw_spine.get("source_file") or fb_spine.get("source_file")
    if spine_src not in valid_audio:
        spine_src = fb_spine.get("source_file") if fb_spine.get("source_file") in valid_audio else (voice_name or (video_names[0] if video_names else None))

    max_spine_dur = float(media_durations.get(spine_src or "", 0.0) or 60.0)
    try:
        t_start = clamp(float(raw_spine.get("trim_start", fb_spine.get("trim_start", 0.0))), 0.0, max(0.0, max_spine_dur - 0.4))
    except (TypeError, ValueError):
        t_start = 0.0
    try:
        t_end = clamp(float(raw_spine.get("trim_end", fb_spine.get("trim_end", max_spine_dur))), t_start + 0.4, max_spine_dur)
    except (TypeError, ValueError):
        t_end = max(t_start + 0.5, max_spine_dur)

    try:
        speed_factor = round(clamp(float(raw_spine.get("speed_factor", fb_spine.get("speed_factor", 1.0))), 0.5, 2.0), 3)
    except (TypeError, ValueError):
        speed_factor = 1.0

    # Keep uploaded music wired whenever present
    chosen_music = raw_spine.get("music_file") or music_name
    if music_name:
        chosen_music = music_name
    elif chosen_music not in ({music_name} if music_name else set()):
        chosen_music = None

    try:
        duck_vol = round(clamp(float(raw_spine.get("music_duck_volume", fb_spine.get("music_duck_volume", 0.12))), 0.05, 0.40), 2)
    except (TypeError, ValueError):
        duck_vol = 0.12
    try:
        swell_vol = round(clamp(float(raw_spine.get("music_swell_volume", fb_spine.get("music_swell_volume", 0.65))), duck_vol, 1.0), 2)
    except (TypeError, ValueError):
        swell_vol = 0.65
    try:
        lpf_val = int(clamp(int(raw_spine.get("lpf_hz", fb_spine.get("lpf_hz", 1400))), 400, 12000))
    except (TypeError, ValueError):
        lpf_val = 1400

    clean_segments: list[dict[str, Any]] = []
    for raw_seg in (plan.get("timeline_segments") or []):
        if not isinstance(raw_seg, dict):
            continue
        seg_type = str(raw_seg.get("type") or "").strip().lower()
        act = int(clamp(int(raw_seg.get("act") or 2), 1, 3))

        if seg_type == "hook_title":
            bg = str(raw_seg.get("bg_media") or "")
            if bg not in valid_visuals:
                bg = (photo_names[0] if photo_names else (video_names[0] if video_names else ""))
            dur = round(clamp(float(raw_seg.get("duration") or 2.5), 1.0, 6.0), 2)
            clean_segments.append({"act": 1, "type": "hook_title", "bg_media": bg, "duration": dur})
        elif seg_type == "beat_collage":
            mlist = [f for f in (raw_seg.get("media_list") or []) if f in valid_visuals]
            if not mlist and photo_names:
                mlist = list(photo_names[:6])
            if mlist:
                dur = round(clamp(float(raw_seg.get("duration") or 4.0), 1.0, 12.0), 2)
                clean_segments.append({"act": 1, "type": "beat_collage", "media_list": mlist, "duration": dur})
        elif seg_type in {"aroll", "broll_muted", "broll"}:
            fname = str(raw_seg.get("file") or "")
            if fname not in valid_visuals:
                continue
            clip_max = float(media_durations.get(fname, 0.0) or 60.0)
            s = clamp(float(raw_seg.get("start") or 0.0), 0.0, max(0.0, clip_max - 0.3))
            e = clamp(float(raw_seg.get("end") or clip_max), s + 0.3, clip_max)
            item: dict[str, Any] = {
                "act": act,
                "type": "broll_muted" if seg_type in {"broll_muted", "broll"} else "aroll",
                "file": fname,
                "start": round(s, 2),
                "end": round(e, 2),
            }
            if raw_seg.get("badge"):
                item["badge"] = str(raw_seg["badge"]).strip()
            clean_segments.append(item)
        elif seg_type == "photo":
            fname = str(raw_seg.get("file") or "")
            if fname not in photo_names:
                continue
            dur = round(clamp(float(raw_seg.get("duration") or 2.5), 0.8, 12.0), 2)
            item = {"act": act, "type": "photo", "file": fname, "duration": dur}
            if raw_seg.get("badge"):
                item["badge"] = str(raw_seg["badge"]).strip()
            clean_segments.append(item)
        elif seg_type == "outro_card":
            dur = round(clamp(float(raw_seg.get("duration") or 2.5), 1.0, 6.0), 2)
            seg_out: dict[str, Any] = {"act": 3, "type": "outro_card", "duration": dur}
            chosen_logo = raw_seg.get("logo") or logo_name
            if chosen_logo and chosen_logo == logo_name:
                seg_out["logo"] = chosen_logo
            bg = str(raw_seg.get("bg_media") or "")
            if bg in valid_visuals:
                seg_out["bg_media"] = bg
            elif photo_names:
                seg_out["bg_media"] = photo_names[-1]
            elif video_names:
                seg_out["bg_media"] = video_names[-1]
            clean_segments.append(seg_out)

    if not clean_segments and fb.get("timeline_segments"):
        clean_segments = list(fb["timeline_segments"])

    clean_captions: list[dict[str, Any]] = []
    for cap in (plan.get("captions") or []):
        if not isinstance(cap, dict):
            continue
        text = str(cap.get("text") or cap.get("Caption Text") or "").strip()
        if not text:
            continue
        try:
            cs = max(0.0, float(cap.get("start", cap.get("Start (s)", 0.0))))
            ce = max(cs + 0.25, float(cap.get("end", cap.get("End (s)", cs + 2.0))))
        except (TypeError, ValueError):
            continue
        hi = str(cap.get("highlight") or cap.get("Highlight Word") or "").strip()
        clean_captions.append({
            "start": round(cs, 2),
            "end": round(ce, 2),
            "text": text,
            "highlight": hi,
        })
    clean_captions.sort(key=lambda c: (c["start"], c["end"]))

    raw_refs = plan.get("references_used")
    refs_used = list(raw_refs) if isinstance(raw_refs, list) else list(fb.get("references_used") or [])

    return {
        "project_title": _str_field("project_title", _humanize_stem(video_names[0] if video_names else (photo_names[0] if photo_names else "Media_Edit"))),
        "event_date_location": _str_field("event_date_location", ""),
        "hook_headline": _str_field("hook_headline", _humanize_stem(video_names[0] if video_names else (photo_names[0] if photo_names else "Media_Edit"))),
        "hook_subline": _str_field("hook_subline", ""),
        "outro_headline": _str_field("outro_headline", _str_field("project_title", "")),
        "outro_subline": _str_field("outro_subline", ""),
        "credits_line": _str_field("credits_line", ""),
        "master_audio_spine": {
            "source_file": spine_src,
            "trim_start": round(t_start, 2),
            "trim_end": round(t_end, 2),
            "speed_factor": speed_factor,
            "music_file": chosen_music,
            "music_duck_volume": duck_vol,
            "music_swell_volume": swell_vol,
            "lpf_hz": lpf_val,
        },
        "timeline_segments": clean_segments,
        "captions": clean_captions,
        "references_used": refs_used,
    }


def generate_edit_plan(
    inspection: dict[str, Any],
    *,
    provider: str = "fallback",  # "fallback" | "gemini" | "openai"
    api_key: str = "",
    base_url: str = "",
    model_name: str = "",
    style_blueprint: dict[str, Any] | None = None,
    target_duration: float = 30.0,
    logo_filename: str | None = None,
    user_context: str = "",
    duck_volume: float = 0.12,
    swell_volume: float = 0.65,
    lpf_hz: int = 1400,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate and validate a deterministic Phase 2 JSON Edit Plan.

    Returns `(validated_plan, director_meta)`.
    """
    videos = [v for v in inspection.get("videos", []) if v.get("role") != "skip"]
    photos = list(inspection.get("photos", []))
    audio_info = inspection.get("audio") or {}
    music_name = (audio_info.get("music") or {}).get("filename")
    voice_name = (audio_info.get("voice") or {}).get("filename")

    media_durations: dict[str, float] = {}
    for v in videos:
        media_durations[v["filename"]] = float(v["probe"].get("duration") or 0.0)
    if voice_name:
        media_durations[voice_name] = float((audio_info.get("voice") or {}).get("probe", {}).get("duration") or 0.0)
    if music_name:
        media_durations[music_name] = float((audio_info.get("music") or {}).get("probe", {}).get("duration") or 0.0)

    fallback = _build_deterministic_fallback_plan(
        inspection,
        style_blueprint=style_blueprint,
        target_duration=target_duration,
        logo_filename=logo_filename,
        user_context=user_context,
        duck_volume=duck_volume,
        swell_volume=swell_volume,
        lpf_hz=lpf_hz,
    )

    notes: list[str] = []
    engine_used = "deterministic_fallback"
    raw_plan = fallback

    chosen_provider = (provider or "fallback").lower().strip()
    env_gemini = os.environ.get("GEMINI_API_KEY", "")
    env_openai = os.environ.get("OPENAI_API_KEY", "")

    if chosen_provider == "gemini":
        key = (api_key or env_gemini).strip()
        if not key:
            notes.append("No Gemini API key provided; used deterministic rule-based Edit Plan.")
        else:
            try:
                prompt = _build_director_prompt(
                    inspection,
                    style_blueprint=style_blueprint,
                    target_duration=target_duration,
                    logo_filename=logo_filename,
                    user_context=user_context,
                    duck_volume=duck_volume,
                    swell_volume=swell_volume,
                    lpf_hz=lpf_hz,
                )
                samples = _collect_visual_samples(inspection)
                raw_plan = _call_gemini_director(
                    prompt,
                    samples,
                    api_key=key,
                    model=model_name or "gemini-2.5-flash",
                )
                engine_used = f"gemini:{model_name or 'gemini-2.5-flash'}"
                notes.append(f"Generated via {engine_used} inspecting {len(samples)} keyframe(s)/thumbnail(s).")
            except Exception as exc:
                notes.append(f"Gemini call failed ({exc}); fell back cleanly to deterministic planner.")
                raw_plan = fallback

    elif chosen_provider == "openai":
        key = (api_key or env_openai).strip()
        is_local = "localhost" in (base_url or "") or "127.0.0.1" in (base_url or "")
        if not key and not is_local:
            notes.append("No OpenAI-compatible API key provided; used deterministic rule-based Edit Plan.")
        else:
            try:
                prompt = _build_director_prompt(
                    inspection,
                    style_blueprint=style_blueprint,
                    target_duration=target_duration,
                    logo_filename=logo_filename,
                    user_context=user_context,
                    duck_volume=duck_volume,
                    swell_volume=swell_volume,
                    lpf_hz=lpf_hz,
                )
                samples = _collect_visual_samples(inspection)
                raw_plan = _call_openai_compat_director(
                    prompt,
                    samples,
                    api_key=key,
                    base_url=base_url or None,
                    model=model_name or "gpt-4o-mini",
                )
                engine_used = f"openai_compat:{model_name or 'gpt-4o-mini'}"
                notes.append(f"Generated via {engine_used} inspecting {len(samples)} keyframe(s)/thumbnail(s).")
            except Exception as exc:
                notes.append(f"OpenAI-compatible call failed ({exc}); fell back cleanly to deterministic planner.")
                raw_plan = fallback
    else:
        notes.append("No LLM key selected; used deterministic content-aware fallback planner (strict trims + real media metadata).")

    validated = validate_edit_plan(
        raw_plan,
        media_durations=media_durations,
        video_names=[v["filename"] for v in videos],
        photo_names=[p["filename"] for p in photos],
        music_name=music_name,
        voice_name=voice_name,
        logo_name=logo_filename,
        fallback_plan=fallback,
    )
    if style_blueprint and style_blueprint.get("references_used") is not None:
        validated["references_used"] = list(style_blueprint.get("references_used") or [])
    return validated, {
        "engine_used": engine_used,
        "notes": notes,
        "defect_count": sum(len(v["defect_report"]["defects"]) for v in videos),
    }


def plan_to_json(plan: dict[str, Any]) -> str:
    """Serialize an Edit Plan cleanly as formatted JSON."""
    return json.dumps(plan, indent=2, ensure_ascii=False)
