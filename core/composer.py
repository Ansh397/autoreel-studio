"""Sequential, low-RAM FFmpeg multi-track composer driven by an approved JSON Edit Plan.

Key v2.0 guarantees:
- Continuous A-Roll Audio Spine extracted ONCE from `master_audio_spine.source_file`
  so speaker narration plays uninterrupted across all Act 2 B-roll cutaways.
- All visual video intermediates are stripped of audio (`-an`), guaranteeing muted
  B-roll chatter never overwrites or interrupts the speaker.
- Frame-accurate start/end trim enforcement on every A-Roll and B-Roll segment.
- Act 1 Hook & Act 3 Outro cards composite transparent Pillow typography directly
  over a real darkened, `boxblur=20:5` frame from the user's own uploaded media.
- Zero hardcoded placeholder titles, slogans, or solid placeholder shapes.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from core import (
    DEFAULT_BG_HEX,
    DEFAULT_PRIMARY_ACCENT,
    DEFAULT_SECONDARY_ACCENT,
    DEFAULT_TEXT_HEX,
    clamp,
    even_int,
    get_ffmpeg_path,
    run_subprocess,
)
from core.audio_engine import build_master_audio_mix
from core.caption_engine import (
    normalize_caption_rows,
    render_caption_pill,
    render_title_overlay_png,
    render_top_badge_png,
)
from core.probe import probe_asset

ProgressCallback = Callable[[float, str], None]


@dataclass
class RenderConfig:
    """Export & style parameters applied while executing an approved JSON Edit Plan."""

    resolution: tuple[int, int] = (1080, 1920)
    fps: int = 30
    target_duration: float = 30.0
    crf: int = 22
    preset: str = "veryfast"
    aspect_mode: str = "blur"  # "blur" | "crop"
    transition: str = "crossfade"  # "hard" | "crossfade" | "dip_black"
    transition_duration: float = 0.35
    downscale_high_res: bool = True

    enable_watermark: bool = False
    watermark_position: str = "top_right"  # "top_right" | "top_left" | "bottom_right"

    bg_hex: str = DEFAULT_BG_HEX
    primary_accent_hex: str = DEFAULT_PRIMARY_ACCENT
    secondary_accent_hex: str = DEFAULT_SECONDARY_ACCENT
    text_hex: str = DEFAULT_TEXT_HEX

    # Audio overrides (default values fall back to edit_plan["master_audio_spine"])
    duck_level: float | None = None
    swell_level: float | None = None
    apply_lpf: bool = True
    lpf_hz: int | None = None
    target_lufs: float = -14.0

    # Beat sync timestamps from core/reference_analyzer.py
    beat_times: list[float] = field(default_factory=list)


def _noop_progress(fraction: float, text: str) -> None:
    _ = (fraction, text)


def _ffmpeg_accent_border_color(hex_color: str) -> str:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        cleaned = "F5B731"
    return f"0x{cleaned}"


def _resolve_media(name: str | None, media_map: dict[str, Path]) -> Path | None:
    if not name:
        return None
    if name in media_map and media_map[name].is_file():
        return media_map[name]
    base = Path(name).name
    if base in media_map and media_map[base].is_file():
        return media_map[base]
    candidate = Path(name)
    if candidate.is_file():
        return candidate
    return None


def _build_reframe_filter(
    *,
    target_w: int,
    target_h: int,
    src_w: int,
    src_h: int,
    aspect_mode: str,
    accent_hex: str,
    fps: int,
    downscale_high_res: bool,
) -> str:
    """Reframe an upright clip onto `(target_w, target_h)` CFR with optional blurred backdrop."""
    src_ratio = (src_w / float(src_h)) if src_w > 0 and src_h > 0 else (target_w / float(target_h))
    tgt_ratio = target_w / float(target_h)
    mismatch = abs(src_ratio - tgt_ratio) / max(tgt_ratio, 0.01) > 0.16

    pre_scale = ""
    if downscale_high_res and (max(src_w, src_h) > 1920 or min(src_w, src_h) > 1080):
        pre_scale = "scale='min(1920,iw)':'min(1920,ih)':force_original_aspect_ratio=decrease,"

    if aspect_mode == "blur" and mismatch:
        border = 2
        inner_max_w = even_int(target_w - 2 * border)
        inner_max_h = even_int(target_h * 0.72 - 2 * border)
        border_color = _ffmpeg_accent_border_color(accent_hex)
        return (
            f"[0:v]{pre_scale}setsar=1,split=2[bgsrc][fgsrc];"
            f"[bgsrc]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
            f"crop={target_w}:{target_h},"
            f"eq=brightness=-0.18:saturation=0.85,"
            f"boxblur=20:5[bg];"
            f"[fgsrc]scale={inner_max_w}:{inner_max_h}:force_original_aspect_ratio=decrease,"
            f"scale=trunc(iw/2)*2:trunc(ih/2)*2,"
            f"pad=iw+{2 * border}:ih+{2 * border}:{border}:{border}:color={border_color}@0.65[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2,fps={fps},format=yuv420p[vout]"
        )

    return (
        f"[0:v]{pre_scale}setsar=1,"
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
        f"crop={target_w}:{target_h},"
        f"fps={fps},format=yuv420p[vout]"
    )


def _render_trimmed_video_segment(
    src_path: Path,
    out_path: Path,
    *,
    trim_start: float,
    trim_end: float,
    target_w: int,
    target_h: int,
    fps: int,
    aspect_mode: str,
    accent_hex: str,
    downscale_high_res: bool,
) -> tuple[Path, float]:
    """Extract a frame-accurately trimmed, strictly MUTED (`-an`) CFR video segment."""
    ffmpeg = get_ffmpeg_path()
    meta = probe_asset(src_path, target_resolution=(target_w, target_h), compute_blur=False)
    src_dur = float(meta.get("duration") or 0.0)

    s = max(0.0, float(trim_start))
    e = float(trim_end)
    if src_dur > 0.1:
        s = clamp(s, 0.0, max(0.0, src_dur - 0.3))
        e = clamp(e, s + 0.3, src_dur)
    dur = max(0.3, round(e - s, 3))

    fg = _build_reframe_filter(
        target_w=target_w,
        target_h=target_h,
        src_w=int(meta.get("display_width") or target_w),
        src_h=int(meta.get("display_height") or target_h),
        aspect_mode=aspect_mode,
        accent_hex=accent_hex,
        fps=fps,
        downscale_high_res=downscale_high_res,
    )

    # Frame-accurate trim: -i before -ss ensures exact boundary enforcement even on long GOPs
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(src_path),
        "-ss",
        f"{s:.3f}",
        "-t",
        f"{dur:.3f}",
        "-filter_complex",
        fg,
        "-map",
        "[vout]",
        "-an",  # Strictly muted — audio comes solely from master_audio_spine!
        "-fps_mode",
        "cfr",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(out_path),
    ]
    run_subprocess(cmd, check=True, timeout=180.0)
    return out_path, dur


def _render_image_segment(
    src_path: Path,
    out_path: Path,
    *,
    duration: float,
    target_w: int,
    target_h: int,
    fps: int,
    aspect_mode: str,
    accent_hex: str,
    ken_burns: bool = True,
) -> Path:
    """Turn a still photo into a muted CFR video segment with gentle Ken Burns zoompan."""
    ffmpeg = get_ffmpeg_path()
    dur = max(0.3, float(duration))
    frames = max(1, int(round(dur * fps)))

    if ken_burns:
        up_w = even_int(target_w * 1.14)
        up_h = even_int(target_h * 1.14)
        zoom_step = 0.08 / max(1, frames)
        if aspect_mode == "blur":
            border = 2
            inner_w = even_int(target_w - 2 * border)
            inner_h = even_int(target_h * 0.72 - 2 * border)
            border_color = _ffmpeg_accent_border_color(accent_hex)
            fg = (
                f"[0:v]setsar=1,split=2[bgsrc][fgsrc];"
                f"[bgsrc]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
                f"crop={target_w}:{target_h},eq=brightness=-0.18:saturation=0.85,boxblur=20:5[bg];"
                f"[fgsrc]scale={inner_w}:{inner_h}:force_original_aspect_ratio=decrease,"
                f"scale=trunc(iw/2)*2:trunc(ih/2)*2,"
                f"pad=iw+{2 * border}:ih+{2 * border}:{border}:{border}:color={border_color}@0.65[fg];"
                f"[bg][fg]overlay=(W-w)/2:(H-h)/2,"
                f"scale={up_w}:{up_h},"
                f"zoompan=z='min(zoom+{zoom_step:.6f},1.08)':d={frames}:"
                f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={target_w}x{target_h}:fps={fps},"
                f"format=yuv420p[vout]"
            )
        else:
            fg = (
                f"[0:v]setsar=1,"
                f"scale={up_w}:{up_h}:force_original_aspect_ratio=increase,"
                f"crop={up_w}:{up_h},"
                f"zoompan=z='min(zoom+{zoom_step:.6f},1.08)':d={frames}:"
                f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={target_w}x{target_h}:fps={fps},"
                f"format=yuv420p[vout]"
            )
        cmd = [
            ffmpeg, "-y", "-v", "error", "-i", str(src_path),
            "-filter_complex", fg, "-map", "[vout]",
            "-frames:v", str(frames), "-an", "-fps_mode", "cfr", "-r", str(fps),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(out_path),
        ]
    else:
        cmd = [
            ffmpeg, "-y", "-v", "error", "-loop", "1", "-framerate", str(fps),
            "-i", str(src_path), "-t", f"{dur:.3f}",
            "-vf", f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
            "-an", "-fps_mode", "cfr", "-r", str(fps),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(out_path),
        ]
    run_subprocess(cmd, check=True, timeout=180.0)
    return out_path


def _extract_backdrop_frame(
    bg_media: Path,
    out_png: Path,
    *,
    is_video: bool,
    target_w: int,
    target_h: int,
    sample_frac: float = 0.5,
) -> Path:
    """Extract a real frame as RGB PNG (avoids JPEG yuvj420p color-range propagation)."""
    ffmpeg = get_ffmpeg_path()
    ts = 0.0
    if is_video:
        info = probe_asset(bg_media, target_resolution=(target_w, target_h), compute_blur=False)
        dur = float(info.get("duration") or 0.0)
        ts = clamp(dur * sample_frac, 0.0, max(0.0, dur - 0.1))

    cmd = [ffmpeg, "-y", "-v", "error"]
    if is_video and ts > 0.05:
        cmd.extend(["-ss", f"{ts:.3f}"])
    cmd.extend([
        "-i",
        str(bg_media),
        "-frames:v",
        "1",
        "-vf",
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase,crop={target_w}:{target_h},format=rgb24",
        str(out_png),
    ])
    run_subprocess(cmd, check=True, timeout=45.0)
    return out_png


def _render_backdrop_title_card(
    bg_media: Path,
    overlay_png: Path,
    out_path: Path,
    *,
    is_video: bool,
    duration: float,
    target_w: int,
    target_h: int,
    fps: int,
    sample_frac: float = 0.35,
) -> Path:
    """Render Act 1 Hook / Act 3 Outro over a darkened, boxblur=20:5 frame of real uploaded media."""
    ffmpeg = get_ffmpeg_path()
    dur = max(0.8, float(duration))
    frames = max(1, int(round(dur * fps)))

    bg_frame = _extract_backdrop_frame(
        bg_media,
        out_path.with_suffix(".bg.png"),
        is_video=is_video,
        target_w=target_w,
        target_h=target_h,
        sample_frac=sample_frac,
    )

    up_w = even_int(target_w * 1.08)
    up_h = even_int(target_h * 1.08)
    zoom_step = 0.045 / max(1, frames)

    # Darken + boxblur=20:5 on real user media, gentle drift motion, crisp RGBA overlay on top
    fg = (
        f"[0:v]setsar=1,scale={up_w}:{up_h}:force_original_aspect_ratio=increase,"
        f"crop={up_w}:{up_h},"
        f"eq=brightness=-0.26:saturation=0.80,"
        f"boxblur=20:5,"
        f"zoompan=z='min(zoom+{zoom_step:.6f},1.045)':d={frames}:"
        f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={target_w}x{target_h}:fps={fps}[bg];"
        f"[1:v]scale={target_w}:{target_h}[txt];"
        f"[bg][txt]overlay=0:0:format=auto,scale=out_range=tv,format=yuv420p[vout]"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(bg_frame),
        "-i",
        str(overlay_png),
        "-filter_complex",
        fg,
        "-map",
        "[vout]",
        "-frames:v",
        str(frames),
        "-an",
        "-fps_mode",
        "cfr",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "tv",
        str(out_path),
    ]
    run_subprocess(cmd, check=True, timeout=120.0)
    return out_path


def _concat_segments_hard(segments: list[Path], out_path: Path, work_dir: Path, fps: int) -> Path:
    if len(segments) == 1:
        shutil.copy2(segments[0], out_path)
        return out_path
    ffmpeg = get_ffmpeg_path()
    concat_list = work_dir / "concat_list.txt"
    lines = [f"file '{str(seg.resolve()).replace(chr(92), '/')}'" for seg in segments]
    concat_list.write_text("\n".join(lines), encoding="utf-8")

    cmd = [
        ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-an", "-fps_mode", "cfr", "-r", str(fps),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        str(out_path),
    ]
    run_subprocess(cmd, check=True, timeout=240.0)
    return out_path


def _concat_segments_xfade(
    segments: list[tuple[Path, float]],
    out_path: Path,
    *,
    fps: int,
    transition_type: str,
    transition_duration: float,
) -> Path:
    if len(segments) == 1:
        shutil.copy2(segments[0][0], out_path)
        return out_path

    ffmpeg = get_ffmpeg_path()
    xfade_name = "fadeblack" if transition_type == "dip_black" else "fade"
    current_path, current_dur = segments[0]

    for idx in range(1, len(segments)):
        next_path, next_dur = segments[idx]
        td = clamp(transition_duration, 0.15, min(current_dur, next_dur) * 0.40)
        offset = max(0.05, current_dur - td)
        step_out = out_path if idx == len(segments) - 1 else out_path.with_name(f"_xfade_{idx}.mp4")
        fg = (
            f"[0:v]settb=AVTB,fps={fps},format=yuv420p[v0];"
            f"[1:v]settb=AVTB,fps={fps},format=yuv420p[v1];"
            f"[v0][v1]xfade=transition={xfade_name}:duration={td:.3f}:offset={offset:.3f},format=yuv420p[vout]"
        )
        cmd = [
            ffmpeg, "-y", "-v", "error", "-i", str(current_path), "-i", str(next_path),
            "-filter_complex", fg, "-map", "[vout]",
            "-an", "-fps_mode", "cfr", "-r", str(fps),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(step_out),
        ]
        run_subprocess(cmd, check=True, timeout=240.0)
        current_path = step_out
        current_dur = max(0.3, current_dur + next_dur - td)

    return out_path


def _snap_durations_to_beats(count: int, total_duration: float, beat_times: list[float]) -> list[float]:
    if count <= 0 or total_duration <= 0.0:
        return []
    if count == 1:
        return [round(total_duration, 3)]

    usable = [float(b) for b in beat_times if 0.35 < float(b) < total_duration - 0.35]
    if len(usable) >= count - 1:
        chosen: list[float] = []
        for i in range(1, count):
            idx = min(len(usable) - 1, int(round(i * (len(usable) - 1) / count)))
            val = usable[idx]
            if not chosen or val - chosen[-1] >= 0.45:
                chosen.append(val)
        if len(chosen) == count - 1:
            pts = [0.0] + chosen + [total_duration]
            return [round(max(0.45, pts[i + 1] - pts[i]), 3) for i in range(count)]

    each = total_duration / count
    return [round(max(0.45, each), 3) for _ in range(count)]


def _apply_overlays_in_batches(
    base_video: Path,
    overlays: list[dict[str, Any]],
    out_video: Path,
    *,
    fps: int,
    crf: int,
    preset: str,
    batch_size: int = 10,
) -> Path:
    if not overlays:
        shutil.copy2(base_video, out_video)
        return out_video

    ffmpeg = get_ffmpeg_path()
    current = base_video
    batches = [overlays[i : i + batch_size] for i in range(0, len(overlays), batch_size)]

    for b_idx, batch in enumerate(batches):
        is_last = b_idx == len(batches) - 1
        step_out = out_video if is_last else out_video.with_name(f"_ovl_{b_idx}.mp4")
        cmd = [ffmpeg, "-y", "-v", "error", "-i", str(current)]
        filter_parts: list[str] = []
        prev_label = "0:v"

        for i, item in enumerate(batch):
            inp_idx = i + 1
            cmd.extend(["-i", str(item["path"])])
            next_label = f"v{inp_idx}"
            ov_input = f"[{inp_idx}:v]"
            if item.get("scale_to"):
                sw, sh = item["scale_to"]
                scaled_label = f"sc{inp_idx}"
                filter_parts.append(f"[{inp_idx}:v]scale={sw}:{sh}:force_original_aspect_ratio=decrease[{scaled_label}]")
                ov_input = f"[{scaled_label}]"

            start, end = item.get("start"), item.get("end")
            enable_part = (
                f":enable='between(t,{float(start):.3f},{float(end):.3f})'"
                if start is not None and end is not None
                else ""
            )
            filter_parts.append(
                f"[{prev_label}]{ov_input}overlay=x={int(item['x'])}:y={int(item['y'])}:format=auto{enable_part}[{next_label}]"
            )
            prev_label = next_label

        filter_parts.append(f"[{prev_label}]format=yuv420p[vfinal]")
        cmd.extend([
            "-filter_complex", ";".join(filter_parts),
            "-map", "[vfinal]", "-an", "-fps_mode", "cfr", "-r", str(fps),
            "-c:v", "libx264", "-preset", preset if is_last else "veryfast",
            "-crf", str(crf if is_last else 18), "-pix_fmt", "yuv420p",
            str(step_out),
        ])
        run_subprocess(cmd, check=True, timeout=240.0)
        current = step_out

    return out_video


def _is_image_file(path: Path) -> bool:
    return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def compose_from_edit_plan(
    *,
    edit_plan: dict[str, Any],
    media_map: dict[str, Path],
    output_mp4: str | Path,
    config: RenderConfig,
    logo_path: str | Path | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Execute an approved Phase 2 JSON Edit Plan with a decoupled A-Roll audio spine."""
    report = progress_cb or _noop_progress
    report(0.03, "Validating Edit Plan & media references…")

    target_w, target_h = even_int(config.resolution[0]), even_int(config.resolution[1])
    fps = int(config.fps) if int(config.fps) in {24, 30, 60} else 30
    crf = int(clamp(config.crf, 18, 28))

    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    logo = Path(logo_path) if (logo_path and Path(logo_path).is_file()) else None

    timeline_plan = list(edit_plan.get("timeline_segments") or [])
    if not timeline_plan:
        raise ValueError("Edit Plan contains no timeline_segments to render.")

    # Any real uploaded visual serves as backup backdrop if a segment omits bg_media
    fallback_visual = next((p for p in media_map.values() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov", ".mkv", ".m4v", ".webm"}), None)
    if fallback_visual is None:
        raise ValueError("At least one uploaded photo or video is required to render.")

    spine = edit_plan.get("master_audio_spine") or {}
    duck_level = float(config.duck_level if config.duck_level is not None else spine.get("music_duck_volume", 0.12))
    swell_level = float(config.swell_level if config.swell_level is not None else spine.get("music_swell_volume", 0.65))
    lpf_hz = int(config.lpf_hz if config.lpf_hz is not None else spine.get("lpf_hz", 1400))

    spine_source_path = _resolve_media(spine.get("source_file"), media_map)
    music_source_path = _resolve_media(spine.get("music_file"), media_map)

    use_xfade = config.transition in {"crossfade", "dip_black"}
    planned_count = sum(
        len(s.get("media_list", [])) if s.get("type") == "beat_collage" else 1
        for s in timeline_plan
    )
    td = clamp(config.transition_duration, 0.15, 0.45) if (use_xfade and planned_count > 1) else 0.0

    with tempfile.TemporaryDirectory(prefix="autoreel_render_") as work_str:
        work = Path(work_str)
        segments: list[tuple[Path, float]] = []
        badge_windows: list[dict[str, Any]] = []
        act1_end_t = 0.0
        act2_start_t: float | None = None
        act2_end_t = 0.0
        running_t = 0.0

        def _record_seg(seg_path: Path, seg_dur: float, act_num: int, badge_label: str = "") -> None:
            nonlocal act1_end_t, act2_start_t, act2_end_t, running_t
            seg_start = running_t if not segments else max(0.0, running_t - td)
            seg_end = seg_start + seg_dur
            segments.append((seg_path, seg_dur))
            running_t = seg_end

            if act_num == 1:
                act1_end_t = max(act1_end_t, seg_end)
            elif act_num == 2:
                if act2_start_t is None:
                    act2_start_t = seg_start
                act2_end_t = max(act2_end_t, seg_end)

            if badge_label.strip():
                badge_windows.append({
                    "badge": badge_label.strip(),
                    "start": round(seg_start, 3),
                    "end": round(seg_end, 3),
                })

        total_plan = len(timeline_plan)
        for idx, seg in enumerate(timeline_plan):
            seg_type = str(seg.get("type") or "").lower()
            act_num = int(seg.get("act") or 2)
            badge = str(seg.get("badge") or "")
            frac = 0.08 + 0.56 * ((idx + 1) / max(1, total_plan))

            if seg_type == "hook_title":
                bg_file = _resolve_media(seg.get("bg_media"), media_map) or fallback_visual
                dur = clamp(float(seg.get("duration") or 2.5), 1.0, 6.0)
                report(frac, "Rendering Act 1 hook card over blurred uploaded media…")
                ovl_png = render_title_overlay_png(
                    work / f"hook_ovl_{idx}.png",
                    resolution=(target_w, target_h),
                    headline=str(edit_plan.get("hook_headline") or ""),
                    subtitle=str(edit_plan.get("hook_subline") or ""),
                    eyebrow=str(edit_plan.get("event_date_location") or ""),
                    logo_path=logo if config.enable_watermark else None,
                    primary_accent_hex=config.primary_accent_hex,
                    secondary_accent_hex=config.secondary_accent_hex,
                    text_hex=config.text_hex,
                )
                out_seg = work / f"seg_{idx:02d}_hook.mp4"
                _render_backdrop_title_card(
                    bg_file,
                    ovl_png,
                    out_seg,
                    is_video=not _is_image_file(bg_file),
                    duration=dur,
                    target_w=target_w,
                    target_h=target_h,
                    fps=fps,
                    sample_frac=0.35,
                )
                _record_seg(out_seg, dur, 1, badge)

            elif seg_type == "beat_collage":
                mlist = [_resolve_media(n, media_map) for n in (seg.get("media_list") or [])]
                valid_photos = [p for p in mlist if p is not None and _is_image_file(p)]
                if not valid_photos:
                    continue
                total_cdur = clamp(float(seg.get("duration") or 4.0), 1.0, 12.0)
                report(frac, f"Rendering beat-synced photo collage ({len(valid_photos)} photo(s))…")
                durs = _snap_durations_to_beats(len(valid_photos), total_cdur, config.beat_times)
                for p_idx, (photo_file, p_dur) in enumerate(zip(valid_photos, durs)):
                    out_seg = work / f"seg_{idx:02d}_col_{p_idx}.mp4"
                    _render_image_segment(
                        photo_file,
                        out_seg,
                        duration=p_dur,
                        target_w=target_w,
                        target_h=target_h,
                        fps=fps,
                        aspect_mode=config.aspect_mode,
                        accent_hex=config.primary_accent_hex,
                        ken_burns=True,
                    )
                    _record_seg(out_seg, p_dur, 1, badge if p_idx == 0 else "")

            elif seg_type in {"aroll", "broll_muted", "broll"}:
                clip_file = _resolve_media(seg.get("file"), media_map)
                if clip_file is None:
                    continue
                s_t = float(seg.get("start") or 0.0)
                e_t = float(seg.get("end") or (s_t + 3.0))
                tag = "B-Roll (muted)" if seg_type != "aroll" else "A-Roll (visual)"
                report(frac, f"Trimming {tag}: {clip_file.name} [{s_t:.2f}s–{e_t:.2f}s]")
                out_seg = work / f"seg_{idx:02d}_{seg_type}.mp4"
                _, actual_dur = _render_trimmed_video_segment(
                    clip_file,
                    out_seg,
                    trim_start=s_t,
                    trim_end=e_t,
                    target_w=target_w,
                    target_h=target_h,
                    fps=fps,
                    aspect_mode=config.aspect_mode,
                    accent_hex=config.primary_accent_hex,
                    downscale_high_res=config.downscale_high_res,
                )
                _record_seg(out_seg, actual_dur, act_num, badge)

            elif seg_type == "photo":
                photo_file = _resolve_media(seg.get("file"), media_map)
                if photo_file is None:
                    continue
                p_dur = clamp(float(seg.get("duration") or 2.5), 0.6, 12.0)
                report(frac, f"Rendering photo segment: {photo_file.name}")
                out_seg = work / f"seg_{idx:02d}_photo.mp4"
                _render_image_segment(
                    photo_file,
                    out_seg,
                    duration=p_dur,
                    target_w=target_w,
                    target_h=target_h,
                    fps=fps,
                    aspect_mode=config.aspect_mode,
                    accent_hex=config.primary_accent_hex,
                    ken_burns=True,
                )
                _record_seg(out_seg, p_dur, act_num, badge)

            elif seg_type == "outro_card":
                bg_file = _resolve_media(seg.get("bg_media"), media_map) or fallback_visual
                seg_logo = _resolve_media(seg.get("logo"), media_map) or logo
                dur = clamp(float(seg.get("duration") or 2.5), 1.0, 6.0)
                report(frac, "Rendering Act 3 outro card over blurred uploaded media…")
                ovl_png = render_title_overlay_png(
                    work / f"outro_ovl_{idx}.png",
                    resolution=(target_w, target_h),
                    headline=str(edit_plan.get("outro_headline") or ""),
                    subtitle=str(edit_plan.get("outro_subline") or ""),
                    sponsor_line=str(edit_plan.get("credits_line") or ""),
                    eyebrow="",
                    logo_path=seg_logo,
                    primary_accent_hex=config.primary_accent_hex,
                    secondary_accent_hex=config.secondary_accent_hex,
                    text_hex=config.text_hex,
                )
                out_seg = work / f"seg_{idx:02d}_outro.mp4"
                _render_backdrop_title_card(
                    bg_file,
                    ovl_png,
                    out_seg,
                    is_video=not _is_image_file(bg_file),
                    duration=dur,
                    target_w=target_w,
                    target_h=target_h,
                    fps=fps,
                    sample_frac=0.75,
                )
                _record_seg(out_seg, dur, 3, badge)

        if not segments:
            raise ValueError("No valid visual segments could be built from the Edit Plan.")

        total_video_dur = round(running_t, 3)

        # === Stitch visual segments ===
        report(0.68, f"Assembling {len(segments)} visual segment(s)…")
        base_video = work / "video_base.mp4"
        if use_xfade and len(segments) > 1:
            _concat_segments_xfade(
                segments,
                base_video,
                fps=fps,
                transition_type=config.transition,
                transition_duration=td,
            )
        else:
            _concat_segments_hard([s[0] for s in segments], base_video, work, fps=fps)

        # === Overlays: per-segment badges, watermark, caption pills ===
        report(0.76, "Rendering per-segment badges & caption pills…")
        overlays: list[dict[str, Any]] = []

        for b_idx, bw in enumerate(badge_windows):
            badge_png, badge_pos = render_top_badge_png(
                work / f"badge_{b_idx:02d}.png",
                bw["badge"],
                resolution=(target_w, target_h),
                accent_hex=config.primary_accent_hex,
                text_hex=config.text_hex,
            )
            overlays.append({
                "path": badge_png,
                "x": badge_pos["x"],
                "y": badge_pos["y"],
                "start": bw["start"],
                "end": max(bw["start"] + 0.1, bw["end"] - 0.05),
            })

        if config.enable_watermark and logo is not None:
            wm_size = max(56, int(round(min(target_w, target_h) * 0.10)))
            pad = max(18, int(round(min(target_w, target_h) * 0.04)))
            if config.watermark_position == "top_left":
                wx, wy = pad, pad
            elif config.watermark_position == "bottom_right":
                wx, wy = target_w - wm_size - pad, target_h - wm_size - pad
            else:
                wx, wy = target_w - wm_size - pad, pad
            overlays.append({
                "path": logo,
                "x": wx,
                "y": wy,
                "scale_to": (wm_size, wm_size),
                "start": 0.0,
                "end": max(0.5, total_video_dur),
            })

        clean_cues = normalize_caption_rows(edit_plan.get("captions") or [], max_duration=total_video_dur)
        for c_idx, cue in enumerate(clean_cues):
            pill_path = work / f"pill_{c_idx:03d}.png"
            _, placement = render_caption_pill(
                cue["Caption Text"],
                highlight_word=cue["Highlight Word"],
                output_path=pill_path,
                resolution=(target_w, target_h),
                accent_hex=config.primary_accent_hex,
                text_hex=config.text_hex,
            )
            overlays.append({
                "path": pill_path,
                "x": placement["x"],
                "y": placement["y"],
                "start": cue["Start (s)"],
                "end": cue["End (s)"],
            })

        overlaid_video = work / "video_overlaid.mp4"
        if overlays:
            report(0.81, f"Compositing {len(overlays)} PNG overlay(s)…")
            _apply_overlays_in_batches(
                base_video,
                overlays,
                overlaid_video,
                fps=fps,
                crf=crf,
                preset=config.preset,
            )
        else:
            overlaid_video = base_video

        # === Decoupled Continuous A-Roll Audio Spine + Ducking Music Mix ===
        report(0.88, "Extracting continuous A-Roll audio spine & mixing ducked music…")
        voice_offset = act2_start_t if act2_start_t is not None else act1_end_t
        act2_visual_dur = (act2_end_t - voice_offset) if (act2_start_t is not None and act2_end_t > voice_offset) else max(0.5, total_video_dur - voice_offset)

        spine_trim_s = float(spine.get("trim_start") or 0.0)
        spine_trim_e = spine.get("trim_end")
        spine_speed = float(spine.get("speed_factor") or 1.0)
        speech_windows = [(voice_offset, min(total_video_dur, voice_offset + act2_visual_dur))] if spine_source_path else []

        # Verify spine actually contains audio before treating it as voice track
        effective_voice: Path | None = None
        if spine_source_path is not None:
            sp_meta = probe_asset(spine_source_path, compute_blur=False)
            if sp_meta.get("has_audio"):
                effective_voice = spine_source_path

        master_audio = work / "master_audio.m4a"
        audio_info = build_master_audio_mix(
            output_path=master_audio,
            work_dir=work / "audio_work",
            target_duration=total_video_dur,
            voice_path=effective_voice,
            music_path=music_source_path,
            speech_windows=speech_windows,
            voice_trim_start=spine_trim_s,
            voice_trim_end=float(spine_trim_e) if spine_trim_e is not None else None,
            voice_start_offset=voice_offset,
            voice_fit_duration=act2_visual_dur if effective_voice else None,
            voice_speed=spine_speed,
            duck_level=duck_level,
            swell_level=swell_level,
            apply_lpf=config.apply_lpf,
            lpf_hz=lpf_hz,
            target_lufs=config.target_lufs,
        )

        # === Final Deterministic CFR H.264 + AAC 48 kHz Stereo Mux ===
        report(0.95, "Muxing final CFR H.264/AAC MP4…")
        ffmpeg = get_ffmpeg_path()
        final_cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(overlaid_video),
            "-i",
            str(master_audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-t",
            f"{total_video_dur:.3f}",
            "-fps_mode",
            "cfr",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            config.preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-color_range",
            "tv",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        run_subprocess(final_cmd, check=True, timeout=240.0)

    report(1.0, "Render complete — temporary workspace cleaned up.")
    return {
        "output_path": str(out_path),
        "target_resolution": [target_w, target_h],
        "fps": fps,
        "target_duration": total_video_dur,
        "crf": crf,
        "audio": audio_info,
        "caption_count": len(clean_cues),
        "badge_count": len(badge_windows),
        "segment_count": len(segments),
        "temp_cleaned": True,
    }
