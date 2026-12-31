"""Sequential, low-RAM FFmpeg multi-track reel assembler (3-Act blueprint)."""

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
    render_title_card_png,
    render_top_badge_png,
)
from core.probe import probe_asset

ProgressCallback = Callable[[float, str], None]


@dataclass
class RenderConfig:
    """Deterministic export & creative parameters for a reel render."""

    resolution: tuple[int, int] = (1080, 1920)
    fps: int = 30
    target_duration: float = 15.0
    crf: int = 22
    preset: str = "veryfast"
    aspect_mode: str = "blur"  # "blur" | "crop"
    transition: str = "hard"  # "hard" | "crossfade" | "dip_black"
    transition_duration: float = 0.35
    downscale_high_res: bool = True

    # Act 1 (Hook)
    enable_hook_card: bool = True
    hook_duration: float = 2.0
    hook_eyebrow: str = "HIGHLIGHT REEL"
    hook_headline: str = "Unforgettable Moments"
    hook_subtitle: str = "Captured in motion"
    hook_collage_duration: float = 3.0

    # Act 3 (Outro)
    enable_outro_card: bool = True
    outro_duration: float = 2.5
    outro_eyebrow: str = "THANK YOU"
    outro_headline: str = "See You Next Time"
    outro_subtitle: str = "Follow for more updates"
    outro_sponsor: str = ""

    # Context badge & watermark
    badge_text: str = ""
    enable_watermark: bool = False
    watermark_position: str = "top_right"  # "top_right" | "top_left" | "bottom_right"

    # Palette (usually filled from style blueprint)
    bg_hex: str = DEFAULT_BG_HEX
    primary_accent_hex: str = DEFAULT_PRIMARY_ACCENT
    secondary_accent_hex: str = DEFAULT_SECONDARY_ACCENT
    text_hex: str = DEFAULT_TEXT_HEX

    # Audio mixing
    duck_level: float = 0.12
    swell_level: float = 0.65
    apply_lpf: bool = True
    lpf_hz: int = 1400
    voice_speed: float = 1.0
    target_lufs: float = -14.0

    # Beat sync (from reference_analyzer)
    beat_times: list[float] = field(default_factory=list)


def _noop_progress(fraction: float, text: str) -> None:
    _ = (fraction, text)


def _ffmpeg_accent_border_color(hex_color: str) -> str:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        cleaned = "F5B731"
    return f"0x{cleaned}"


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
    """Build filtergraph converting any upright clip to target CFR `(target_w, target_h)`.

    Uses a darkened blurred ambient backdrop when `aspect_mode == 'blur'` and aspect ratios
    diverge meaningfully (e.g., 16:9 or 4:3 inside 9:16), plus a subtle accent border.
    """
    src_ratio = (src_w / float(src_h)) if src_w > 0 and src_h > 0 else (target_w / float(target_h))
    tgt_ratio = target_w / float(target_h)
    mismatch = abs(src_ratio - tgt_ratio) / max(tgt_ratio, 0.01) > 0.16

    pre_scale = ""
    if downscale_high_res and (max(src_w, src_h) > 1920 or min(src_w, src_h) > 1080):
        # Cap decoding size smoothly before branching to protect Cloud RAM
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


def _render_video_segment(
    src_path: str | Path,
    out_path: Path,
    *,
    duration: float,
    target_w: int,
    target_h: int,
    fps: int,
    aspect_mode: str,
    accent_hex: str,
    downscale_high_res: bool,
    start_sec: float = 0.0,
) -> Path:
    """Normalize a single video clip (or slice) into a CFR yuv420p silent intermediate MP4."""
    ffmpeg = get_ffmpeg_path()
    meta = probe_asset(src_path, target_resolution=(target_w, target_h), compute_blur=False)
    src_dur = float(meta.get("duration") or 0.0)
    dur = max(0.3, float(duration))

    # NOTE: FFmpeg 6-9 autorotates Display Matrix metadata by default so display_w/h
    # reflect the frame dimensions entering the filtergraph.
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

    cmd = [ffmpeg, "-y", "-v", "error"]
    if src_dur > 0.1 and (src_dur - start_sec) < dur - 0.05:
        # Loop gracefully if clip is shorter than its allocated timeline slot
        cmd.extend(["-stream_loop", "-1"])
    if start_sec > 0.01 and src_dur > start_sec + 0.2:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend([
        "-i",
        str(src_path),
        "-t",
        f"{dur:.3f}",
        "-filter_complex",
        fg,
        "-map",
        "[vout]",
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
        str(out_path),
    ])
    run_subprocess(cmd, check=True, timeout=180.0)
    return out_path


def _render_image_segment(
    src_path: str | Path,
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
    """Turn a still image into a CFR video segment with optional gentle Ken Burns zoompan."""
    ffmpeg = get_ffmpeg_path()
    dur = max(0.3, float(duration))
    frames = max(1, int(round(dur * fps)))

    if ken_burns:
        # Slight pre-upscale prevents pixel stepping during zoompan while keeping RAM modest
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
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(src_path),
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
            str(out_path),
        ]
    else:
        # Static title/outro card — fast loop + CFR encode
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-loop",
            "1",
            "-framerate",
            str(fps),
            "-i",
            str(src_path),
            "-t",
            f"{dur:.3f}",
            "-vf",
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,format=yuv420p",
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
            str(out_path),
        ]
    run_subprocess(cmd, check=True, timeout=180.0)
    return out_path


def _concat_segments_hard(segments: list[Path], out_path: Path, work_dir: Path, fps: int) -> Path:
    """Lossless/fast stream concat of uniform CFR intermediate segments."""
    if len(segments) == 1:
        shutil.copy2(segments[0], out_path)
        return out_path
    ffmpeg = get_ffmpeg_path()
    concat_list = work_dir / "concat_list.txt"
    lines = []
    for seg in segments:
        escaped = str(seg.resolve()).replace("\\", "/").replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    concat_list.write_text("\n".join(lines), encoding="utf-8")

    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list),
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
    """Join segments pairwise sequentially via FFmpeg xfade to stay ultra low-RAM."""
    if not segments:
        raise ValueError("No video segments to concatenate.")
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
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(current_path),
            "-i",
            str(next_path),
            "-filter_complex",
            fg,
            "-map",
            "[vout]",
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
            str(step_out),
        ]
        run_subprocess(cmd, check=True, timeout=240.0)
        current_path = step_out
        current_dur = max(0.3, current_dur + next_dur - td)

    return out_path


def _snap_durations_to_beats(count: int, total_duration: float, beat_times: list[float]) -> list[float]:
    """Allocate `count` photo collage durations snapped to librosa beat timestamps when available."""
    if count <= 0 or total_duration <= 0.0:
        return []
    if count == 1:
        return [round(total_duration, 3)]

    usable_beats = [float(b) for b in beat_times if 0.35 < float(b) < total_duration - 0.35]
    if len(usable_beats) >= count - 1:
        # Choose evenly spaced indices from usable beats
        chosen: list[float] = []
        for i in range(1, count):
            idx = min(len(usable_beats) - 1, int(round(i * (len(usable_beats) - 1) / count)))
            val = usable_beats[idx]
            if not chosen or val - chosen[-1] >= 0.45:
                chosen.append(val)
        if len(chosen) == count - 1:
            points = [0.0] + chosen + [total_duration]
            return [round(max(0.45, points[i + 1] - points[i]), 3) for i in range(count)]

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
    target_w: int,
    target_h: int,
    batch_size: int = 10,
) -> Path:
    """Apply RGBA PNG overlays (captions, badge, watermark) in low-RAM batches."""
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
            x = int(item["x"])
            y = int(item["y"])
            ov_input = f"[{inp_idx}:v]"

            if item.get("scale_to"):
                sw, sh = item["scale_to"]
                scaled_label = f"sc{inp_idx}"
                filter_parts.append(
                    f"[{inp_idx}:v]scale={sw}:{sh}:force_original_aspect_ratio=decrease[{scaled_label}]"
                )
                ov_input = f"[{scaled_label}]"

            start = item.get("start")
            end = item.get("end")
            enable_part = ""
            if start is not None and end is not None:
                enable_part = f":enable='between(t,{float(start):.3f},{float(end):.3f})'"

            filter_parts.append(
                f"[{prev_label}]{ov_input}overlay=x={x}:y={y}:format=auto{enable_part}[{next_label}]"
            )
            prev_label = next_label

        filter_parts.append(f"[{prev_label}]format=yuv420p[vfinal]")
        cmd.extend([
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vfinal]",
            "-an",
            "-fps_mode",
            "cfr",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            preset if is_last else "veryfast",
            "-crf",
            str(crf if is_last else 18),
            "-pix_fmt",
            "yuv420p",
            str(step_out),
        ])
        run_subprocess(cmd, check=True, timeout=240.0)
        current = step_out

    return out_video


def _extract_aroll_audio_stem(
    aroll_paths: list[Path],
    out_wav: Path,
    *,
    segment_durations: list[float],
    work_dir: Path,
) -> Path | None:
    """Concatenate available A-roll audio aligned to Act 2 video slices."""
    ffmpeg = get_ffmpeg_path()
    chunks: list[Path] = []
    any_real_audio = False

    for idx, (clip_path, dur) in enumerate(zip(aroll_paths, segment_durations)):
        info = probe_asset(clip_path, compute_blur=False)
        chunk_wav = work_dir / f"aroll_aud_{idx}.wav"
        if info.get("has_audio"):
            any_real_audio = True
            cmd = [
                ffmpeg,
                "-y",
                "-v",
                "error",
            ]
            if float(info.get("duration") or 0.0) < dur - 0.05:
                cmd.extend(["-stream_loop", "-1"])
            cmd.extend([
                "-i",
                str(clip_path),
                "-vn",
                "-t",
                f"{dur:.3f}",
                "-af",
                f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,apad=whole_dur={dur:.3f},atrim=0:{dur:.3f}",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_f32le",
                str(chunk_wav),
            ])
        else:
            cmd = [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000:cl=stereo",
                "-t",
                f"{dur:.3f}",
                "-c:a",
                "pcm_f32le",
                str(chunk_wav),
            ]
        run_subprocess(cmd, check=True, timeout=90.0)
        chunks.append(chunk_wav)

    if not any_real_audio or not chunks:
        return None
    if len(chunks) == 1:
        shutil.copy2(chunks[0], out_wav)
        return out_wav

    lst = work_dir / "aroll_audio_concat.txt"
    lst.write_text(
        "\n".join(f"file '{str(c.resolve()).replace(chr(92), '/')}'" for c in chunks),
        encoding="utf-8",
    )
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(lst),
        "-c:a",
        "pcm_f32le",
        str(out_wav),
    ]
    run_subprocess(cmd, check=True, timeout=120.0)
    return out_wav


def compose_reel(
    *,
    output_mp4: str | Path,
    config: RenderConfig,
    aroll_videos: list[str | Path] | None = None,
    broll_videos: list[str | Path] | None = None,
    photos: list[str | Path] | None = None,
    music_path: str | Path | None = None,
    voice_path: str | Path | None = None,
    logo_path: str | Path | None = None,
    caption_rows: list[dict[str, Any]] | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Assemble a complete 3-Act CFR H.264/AAC social reel into `output_mp4`.

    All intermediate frames and stems live strictly inside a TemporaryDirectory and
    are automatically deleted on exit.
    """
    report = progress_cb or _noop_progress
    report(0.03, "Preparing workspace and validating assets…")

    target_w, target_h = even_int(config.resolution[0]), even_int(config.resolution[1])
    fps = int(config.fps) if int(config.fps) in {24, 30, 60} else 30
    target_duration = max(2.0, float(config.target_duration))
    crf = int(clamp(config.crf, 18, 28))

    arolls = [Path(p) for p in (aroll_videos or []) if p and Path(p).is_file()]
    brolls = [Path(p) for p in (broll_videos or []) if p and Path(p).is_file()]
    imgs = [Path(p) for p in (photos or []) if p and Path(p).is_file()]
    logo = Path(logo_path) if (logo_path and Path(logo_path).is_file()) else None
    music = Path(music_path) if (music_path and Path(music_path).is_file()) else None
    voice = Path(voice_path) if (voice_path and Path(voice_path).is_file()) else None

    if not arolls and not brolls and not imgs and not config.enable_hook_card and not config.enable_outro_card:
        raise ValueError("Provide at least one video clip, photo, or enable an Act 1/Act 3 title card.")

    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Plan 3-Act duration budget
    use_hook = bool(config.enable_hook_card and target_duration >= 6.0)
    use_outro = bool(config.enable_outro_card and target_duration >= 6.0)
    hook_dur = clamp(config.hook_duration, 1.0, min(3.5, target_duration * 0.22)) if use_hook else 0.0
    outro_dur = clamp(config.outro_duration, 1.2, min(4.0, target_duration * 0.25)) if use_outro else 0.0

    # Reserve photo collage inside Act 1 only if videos exist too; otherwise photos drive Act 2
    collage_imgs: list[Path] = []
    act2_photos: list[Path] = []
    if imgs and (arolls or brolls):
        collage_imgs = imgs[:4]
        collage_dur = clamp(config.hook_collage_duration, 1.2, min(5.0, target_duration * 0.28))
    elif imgs:
        collage_dur = 0.0
        act2_photos = imgs
    else:
        collage_dur = 0.0

    # Compute transition overlap allowance so total output hits target_duration cleanly
    use_xfade = config.transition in {"crossfade", "dip_black"}
    planned_seg_count = (
        (1 if use_hook else 0)
        + len(collage_imgs)
        + max(0, len(arolls) + len(brolls) + len(act2_photos))
        + (1 if use_outro else 0)
    )
    td = clamp(config.transition_duration, 0.15, 0.50) if (use_xfade and planned_seg_count > 1) else 0.0

    # Total pre-overlap segment duration needed
    overlap_budget = max(0, planned_seg_count - 1) * td
    # Keep overlap safe relative to target duration
    if overlap_budget > target_duration * 0.28:
        td = max(0.15, (target_duration * 0.25) / max(1, planned_seg_count - 1))
        overlap_budget = max(0, planned_seg_count - 1) * td

    act2_dur = max(1.0, target_duration + overlap_budget - hook_dur - collage_dur - outro_dur)
    act1_total_approx = hook_dur + collage_dur - (len(collage_imgs) * td if use_xfade else 0.0)
    act2_start_time = max(0.0, act1_total_approx)

    with tempfile.TemporaryDirectory(prefix="autoreel_render_") as work_str:
        work = Path(work_str)
        segments: list[tuple[Path, float]] = []
        aroll_audio_pairs: list[tuple[Path, float]] = []

        # === ACT 1: Hook title card + beat-synced photo collage ===
        if use_hook:
            report(0.10, "Rendering Act 1 hook title card…")
            hook_png = render_title_card_png(
                work / "act1_hook.png",
                resolution=(target_w, target_h),
                headline=config.hook_headline,
                subtitle=config.hook_subtitle,
                eyebrow=config.hook_eyebrow,
                logo_path=logo if config.enable_watermark else None,
                bg_hex=config.bg_hex,
                primary_accent_hex=config.primary_accent_hex,
                secondary_accent_hex=config.secondary_accent_hex,
                text_hex=config.text_hex,
            )
            seg_path = _render_image_segment(
                hook_png,
                work / "seg_act1_hook.mp4",
                duration=hook_dur,
                target_w=target_w,
                target_h=target_h,
                fps=fps,
                aspect_mode="crop",
                accent_hex=config.primary_accent_hex,
                ken_burns=False,
            )
            segments.append((seg_path, hook_dur))

        if collage_imgs:
            report(0.18, "Rendering Act 1 beat-synced photo collage…")
            collage_durs = _snap_durations_to_beats(len(collage_imgs), collage_dur, config.beat_times)
            for idx, (img_path, dur) in enumerate(zip(collage_imgs, collage_durs)):
                seg_path = _render_image_segment(
                    img_path,
                    work / f"seg_act1_photo_{idx}.mp4",
                    duration=dur,
                    target_w=target_w,
                    target_h=target_h,
                    fps=fps,
                    aspect_mode=config.aspect_mode,
                    accent_hex=config.primary_accent_hex,
                    ken_burns=True,
                )
                segments.append((seg_path, dur))

        # === ACT 2: Intercut A-Roll & B-Roll (or photo story if photo-only) ===
        report(0.32, "Normalizing Act 2 main clips sequentially (low-RAM)…")
        act2_items: list[tuple[str, Path]] = []
        if arolls or brolls:
            # Interleave A-roll and B-roll smoothly: A0, B0, A1, B1...
            max_len = max(len(arolls), len(brolls))
            for i in range(max_len):
                if i < len(arolls):
                    act2_items.append(("aroll", arolls[i]))
                if i < len(brolls):
                    act2_items.append(("broll", brolls[i]))
        elif act2_photos:
            for p in act2_photos:
                act2_items.append(("photo", p))

        if act2_items:
            raw_durs: list[float] = []
            for kind, p in act2_items:
                if kind == "photo":
                    raw_durs.append(2.5)
                else:
                    info = probe_asset(p, target_resolution=(target_w, target_h), compute_blur=False)
                    raw_durs.append(max(1.0, float(info.get("duration") or 2.5)))
            scale_factor = act2_dur / max(0.1, sum(raw_durs))
            alloc_durs = [max(0.5, round(d * scale_factor, 3)) for d in raw_durs]
            # Correct rounding drift on last segment
            drift = round(act2_dur - sum(alloc_durs), 3)
            alloc_durs[-1] = max(0.5, round(alloc_durs[-1] + drift, 3))

            for idx, ((kind, clip_path), dur) in enumerate(zip(act2_items, alloc_durs)):
                frac = 0.32 + 0.25 * ((idx + 1) / len(act2_items))
                report(frac, f"Processing Act 2 segment {idx + 1}/{len(act2_items)}: {clip_path.name}")
                seg_out = work / f"seg_act2_{idx}.mp4"
                if kind == "photo":
                    _render_image_segment(
                        clip_path,
                        seg_out,
                        duration=dur,
                        target_w=target_w,
                        target_h=target_h,
                        fps=fps,
                        aspect_mode=config.aspect_mode,
                        accent_hex=config.primary_accent_hex,
                        ken_burns=True,
                    )
                else:
                    _render_video_segment(
                        clip_path,
                        seg_out,
                        duration=dur,
                        target_w=target_w,
                        target_h=target_h,
                        fps=fps,
                        aspect_mode=config.aspect_mode,
                        accent_hex=config.primary_accent_hex,
                        downscale_high_res=config.downscale_high_res,
                    )
                    if kind == "aroll":
                        aroll_audio_pairs.append((clip_path, dur))
                segments.append((seg_out, dur))

        # === ACT 3: Branded Outro Card ===
        if use_outro:
            report(0.60, "Rendering Act 3 branded outro card…")
            outro_png = render_title_card_png(
                work / "act3_outro.png",
                resolution=(target_w, target_h),
                headline=config.outro_headline,
                subtitle=config.outro_subtitle,
                sponsor_line=config.outro_sponsor,
                eyebrow=config.outro_eyebrow,
                logo_path=logo,
                bg_hex=config.bg_hex,
                primary_accent_hex=config.primary_accent_hex,
                secondary_accent_hex=config.secondary_accent_hex,
                text_hex=config.text_hex,
            )
            seg_path = _render_image_segment(
                outro_png,
                work / "seg_act3_outro.mp4",
                duration=outro_dur,
                target_w=target_w,
                target_h=target_h,
                fps=fps,
                aspect_mode="crop",
                accent_hex=config.primary_accent_hex,
                ken_burns=False,
            )
            segments.append((seg_path, outro_dur))

        # === Stitch Segments ===
        report(0.66, "Assembling timeline transitions…")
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

        # === Overlays: Badge, Watermark, Caption Pills ===
        report(0.75, "Rendering Pillow RGBA badges & caption pills…")
        overlays: list[dict[str, Any]] = []

        if config.badge_text.strip():
            badge_end = max(0.5, target_duration - outro_dur)
            badge_png, badge_pos = render_top_badge_png(
                work / "top_badge.png",
                config.badge_text,
                resolution=(target_w, target_h),
                accent_hex=config.primary_accent_hex,
                text_hex=config.text_hex,
            )
            overlays.append({
                "path": badge_png,
                "x": badge_pos["x"],
                "y": badge_pos["y"],
                "start": 0.0 if not use_hook else hook_dur,
                "end": badge_end,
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
                "end": max(0.5, target_duration - outro_dur),
            })

        clean_cues = normalize_caption_rows(caption_rows or [], max_duration=target_duration)
        for idx, cue in enumerate(clean_cues):
            pill_path = work / f"pill_{idx:03d}.png"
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
            report(0.80, f"Compositing {len(overlays)} PNG overlay(s)…")
            _apply_overlays_in_batches(
                base_video,
                overlays,
                overlaid_video,
                fps=fps,
                crf=crf,
                preset=config.preset,
                target_w=target_w,
                target_h=target_h,
            )
        else:
            overlaid_video = base_video

        # === Audio Mixing & 2-Pass LUFS Mastering ===
        report(0.88, "Mixing audio, applying ducking envelope & mastering LUFS…")
        effective_voice: Path | None = voice
        voice_offset = 0.0
        speech_windows: list[tuple[float, float]] = []

        if voice is not None:
            voice_offset = act2_start_time if (use_hook and target_duration >= 8.0) else 0.0
            speech_end = max(voice_offset + 0.5, target_duration - outro_dur)
            speech_windows = [(voice_offset, speech_end)]
        elif aroll_audio_pairs:
            aroll_stem = _extract_aroll_audio_stem(
                [p for p, _ in aroll_audio_pairs],
                work / "aroll_combined.wav",
                segment_durations=[d for _, d in aroll_audio_pairs],
                work_dir=work,
            )
            if aroll_stem is not None:
                effective_voice = aroll_stem
                voice_offset = act2_start_time
                speech_end = max(voice_offset + 0.5, target_duration - outro_dur)
                speech_windows = [(voice_offset, speech_end)]

        master_audio = work / "master_audio.m4a"
        audio_info = build_master_audio_mix(
            output_path=master_audio,
            work_dir=work / "audio_work",
            target_duration=target_duration,
            voice_path=effective_voice,
            music_path=music,
            speech_windows=speech_windows,
            voice_start_offset=voice_offset,
            voice_speed=config.voice_speed,
            duck_level=config.duck_level,
            swell_level=config.swell_level,
            apply_lpf=config.apply_lpf,
            lpf_hz=config.lpf_hz,
            target_lufs=config.target_lufs,
        )

        # === Final Deterministic CFR H.264 + AAC 48kHz Stereo Mux ===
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
            f"{target_duration:.3f}",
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

    report(1.0, "Render complete — temporary files cleaned up.")
    return {
        "output_path": str(out_path),
        "target_resolution": [target_w, target_h],
        "fps": fps,
        "target_duration": target_duration,
        "crf": crf,
        "audio": audio_info,
        "caption_count": len(clean_cues),
        "segment_count": len(segments),
        "temp_cleaned": True,
    }
