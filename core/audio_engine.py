"""Deterministic FFmpeg audio stem processing, ducking envelope, and LUFS mastering."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from core import clamp, get_ffmpeg_path, run_subprocess

_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def build_atempo_chain(speed_factor: float) -> list[str]:
    """Build pitch-preserving FFmpeg `atempo` filters, chaining stages outside [0.5, 2.0]."""
    factor = clamp(float(speed_factor), 0.25, 4.0)
    if abs(factor - 1.0) < 0.005:
        return []

    stages: list[float] = []
    remaining = factor
    while remaining > 2.0:
        stages.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        stages.append(0.5)
        remaining /= 0.5
    stages.append(remaining)
    return [f"atempo={s:.5f}" for s in stages]


def _merge_windows(windows: Sequence[tuple[float, float]], duration: float) -> list[tuple[float, float]]:
    cleaned: list[tuple[float, float]] = []
    for s, e in windows:
        cs = clamp(float(s), 0.0, duration)
        ce = clamp(float(e), 0.0, duration)
        if ce - cs >= 0.05:
            cleaned.append((cs, ce))
    if not cleaned:
        return []
    cleaned.sort(key=lambda w: w[0])
    merged = [cleaned[0]]
    for s, e in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + 0.2:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def build_ducking_expression(
    speech_windows: Sequence[tuple[float, float]],
    *,
    duration: float,
    duck_level: float = 0.12,
    swell_level: float = 0.65,
    ramp_down_sec: float = 0.30,
    ramp_up_sec: float = 0.40,
) -> str:
    """Build a smooth piecewise-linear FFmpeg volume expression for music ducking.

    Music holds at `swell_level` (0.65) during non-speech intro/outro sections
    and smoothly ducks to `duck_level` (default 0.12) across speech windows.
    """
    duck = clamp(float(duck_level), 0.02, 1.0)
    swell = clamp(float(swell_level), duck, 1.0)
    merged = _merge_windows(speech_windows, duration)
    if not merged:
        return f"{swell:.4f}"

    # Build nested if(cond, val, fallback) expression from bottom up.
    # Single-quoted filter expressions preserve commas safely in FFmpeg.
    diff = swell - duck
    expr = f"{swell:.4f}"

    for s, e in reversed(merged):
        # Hold inside speech window
        expr = f"if(between(t,{s:.3f},{e:.3f}),{duck:.4f},{expr})"
        # Ramp down before speech
        if s > 0.05 and ramp_down_sec > 0.01:
            rs = max(0.0, s - ramp_down_sec)
            span = max(0.001, s - rs)
            ramp_expr = f"({swell:.4f}-{diff:.4f}*(t-{rs:.3f})/{span:.3f})"
            expr = f"if(between(t,{rs:.3f},{s:.3f}),{ramp_expr},{expr})"
        # Ramp up after speech
        if e < duration - 0.05 and ramp_up_sec > 0.01:
            re_end = min(duration, e + ramp_up_sec)
            span = max(0.001, re_end - e)
            ramp_expr = f"({duck:.4f}+{diff:.4f}*(t-{e:.3f})/{span:.3f})"
            expr = f"if(between(t,{e:.3f},{re_end:.3f}),{ramp_expr},{expr})"

    return expr


def _build_enable_expr(windows: Sequence[tuple[float, float]]) -> str:
    if not windows:
        return "0"
    return "+".join(f"between(t,{s:.3f},{e:.3f})" for s, e in windows)


def process_voice_stem(
    input_path: str | Path,
    output_wav: str | Path,
    *,
    speed_factor: float = 1.0,
    target_duration: float | None = None,
    start_offset: float = 0.0,
    voice_lufs: float = -15.0,
) -> Path:
    """Process voice/A-roll audio: pitch-preserving speed adjustment & -15 LUFS norm."""
    ffmpeg = get_ffmpeg_path()
    out = Path(output_wav)
    out.parent.mkdir(parents=True, exist_ok=True)

    filters: list[str] = build_atempo_chain(speed_factor)
    filters.append(f"loudnorm=I={voice_lufs:.1f}:TP=-1.5:LRA=9")
    filters.append("aresample=48000")
    filters.append("aformat=sample_fmts=fltp:channel_layouts=stereo")

    delay_ms = int(round(max(0.0, start_offset) * 1000.0))
    if delay_ms > 0:
        filters.append(f"adelay={delay_ms}|{delay_ms}")

    if target_duration is not None and target_duration > 0:
        filters.append(f"apad=whole_dur={target_duration:.3f}")
        filters.append(f"atrim=0:{target_duration:.3f}")
        filters.append("asetpts=PTS-STARTPTS")

    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-af",
        ",".join(filters),
        "-ar",
        "48000",
        "-ac",
        "2",
        "-c:a",
        "pcm_f32le",
        str(out),
    ]
    run_subprocess(cmd, check=True, timeout=180.0)
    return out


def prepare_music_bed(
    input_path: str | Path,
    output_wav: str | Path,
    *,
    target_duration: float,
    speech_windows: Sequence[tuple[float, float]] = (),
    duck_level: float = 0.12,
    swell_level: float = 0.65,
    apply_lpf: bool = True,
    lpf_hz: int = 1400,
    fade_in_sec: float = 0.6,
    fade_out_sec: float = 1.2,
) -> Path:
    """Loop, trim, fade, warm-LPF under speech, and dynamically duck background music."""
    ffmpeg = get_ffmpeg_path()
    out = Path(output_wav)
    out.parent.mkdir(parents=True, exist_ok=True)

    duration = max(0.5, float(target_duration))
    fade_in = min(fade_in_sec, duration * 0.25)
    fade_out = min(fade_out_sec, duration * 0.30)
    fade_out_start = max(0.0, duration - fade_out)

    merged_windows = _merge_windows(speech_windows, duration)
    duck_expr = build_ducking_expression(
        merged_windows,
        duration=duration,
        duck_level=duck_level,
        swell_level=swell_level,
    )

    filters: list[str] = [
        f"atrim=0:{duration:.3f}",
        "asetpts=PTS-STARTPTS",
        "aresample=48000",
        "aformat=sample_fmts=fltp:channel_layouts=stereo",
    ]
    if apply_lpf and merged_windows:
        enable_expr = _build_enable_expr(merged_windows)
        freq = int(clamp(lpf_hz, 400, 12000))
        filters.append(f"lowpass=f={freq}:enable='{enable_expr}'")
    elif apply_lpf and not speech_windows:
        # Leave bright if no speech is present
        pass

    filters.append(f"volume='{duck_expr}':eval=frame")
    if fade_in > 0.05:
        filters.append(f"afade=t=in:st=0:d={fade_in:.3f}")
    if fade_out > 0.05:
        filters.append(f"afade=t=out:st={fade_out_start:.3f}:d={fade_out:.3f}")

    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-stream_loop",
        "-1",
        "-i",
        str(input_path),
        "-vn",
        "-t",
        f"{duration:.3f}",
        "-af",
        ",".join(filters),
        "-ar",
        "48000",
        "-ac",
        "2",
        "-c:a",
        "pcm_f32le",
        str(out),
    ]
    run_subprocess(cmd, check=True, timeout=180.0)
    return out


def _measure_loudnorm(input_path: Path, target_lufs: float, target_tp: float = -1.2, target_lra: float = 7.0) -> dict[str, Any] | None:
    ffmpeg = get_ffmpeg_path()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-i",
        str(input_path),
        "-af",
        f"loudnorm=I={target_lufs:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f}:print_format=json",
        "-f",
        "null",
        "-",
    ]
    res = run_subprocess(cmd, check=False, timeout=120.0)
    match = _JSON_BLOCK_RE.search(res.stderr or "")
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    # Skip 2-pass linear normalization on pure silence
    for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
        val = str(data.get(key, "")).strip().lower()
        if not val or "inf" in val or "nan" in val:
            return None
    return data


def normalize_master_audio(
    input_path: str | Path,
    output_path: str | Path,
    *,
    target_lufs: float = -14.0,
    target_tp: float = -1.2,
    target_lra: float = 7.0,
    target_duration: float | None = None,
    codec: str = "aac",
    bitrate: str = "192k",
) -> Path:
    """Apply deterministic 2-pass EBU R128 loudness normalization at 48 kHz stereo."""
    ffmpeg = get_ffmpeg_path()
    src = Path(input_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lufs = clamp(float(target_lufs), -24.0, -9.0)
    measured = _measure_loudnorm(src, lufs, target_tp=target_tp, target_lra=target_lra)

    if measured is not None:
        ln_filter = (
            f"loudnorm=I={lufs:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f}"
            f":measured_I={measured['input_i']}"
            f":measured_TP={measured['input_tp']}"
            f":measured_LRA={measured['input_lra']}"
            f":measured_thresh={measured['input_thresh']}"
            f":offset={measured['target_offset']}"
            ":linear=true:print_format=summary"
        )
    else:
        ln_filter = f"loudnorm=I={lufs:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f}"

    filters = [
        ln_filter,
        "aresample=48000",
        "aformat=sample_fmts=fltp:channel_layouts=stereo",
    ]
    if target_duration is not None and target_duration > 0:
        filters.append(f"apad=whole_dur={target_duration:.3f}")
        filters.append(f"atrim=0:{target_duration:.3f}")

    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-af",
        ",".join(filters),
        "-ar",
        "48000",
        "-ac",
        "2",
    ]
    if codec == "aac":
        cmd.extend(["-c:a", "aac", "-b:a", bitrate])
    else:
        cmd.extend(["-c:a", codec])
    cmd.append(str(out))
    run_subprocess(cmd, check=True, timeout=180.0)
    return out


def create_silence_track(output_path: str | Path, duration: float) -> Path:
    """Create a deterministic 48 kHz stereo silent track as fallback."""
    ffmpeg = get_ffmpeg_path()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.5, float(duration))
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
        "pcm_f32le" if out.suffix.lower() == ".wav" else "aac",
        str(out),
    ]
    run_subprocess(cmd, check=True, timeout=60.0)
    return out


def build_master_audio_mix(
    *,
    output_path: str | Path,
    work_dir: str | Path,
    target_duration: float,
    voice_path: str | Path | None = None,
    music_path: str | Path | None = None,
    speech_windows: Sequence[tuple[float, float]] = (),
    voice_start_offset: float = 0.0,
    voice_speed: float = 1.0,
    duck_level: float = 0.12,
    swell_level: float = 0.65,
    apply_lpf: bool = True,
    lpf_hz: int = 1400,
    target_lufs: float = -14.0,
) -> dict[str, Any]:
    """Mix voice stem and ducked music bed into a mastered 48 kHz stereo track."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out = Path(output_path)
    dur = max(0.5, float(target_duration))

    has_voice = bool(voice_path and Path(voice_path).is_file())
    has_music = bool(music_path and Path(music_path).is_file())

    if not has_voice and not has_music:
        create_silence_track(out, dur)
        return {
            "output_path": str(out),
            "mode": "silence_fallback",
            "has_voice": False,
            "has_music": False,
            "target_lufs": target_lufs,
        }

    voice_wav: Path | None = None
    music_wav: Path | None = None

    if has_voice:
        voice_wav = process_voice_stem(
            voice_path,  # type: ignore[arg-type]
            work / "stem_voice.wav",
            speed_factor=voice_speed,
            target_duration=dur,
            start_offset=voice_start_offset,
            voice_lufs=-15.0,
        )

    effective_windows = list(speech_windows)
    if has_voice and not effective_windows:
        effective_windows = [(max(0.0, voice_start_offset), dur)]

    if has_music:
        music_wav = prepare_music_bed(
            music_path,  # type: ignore[arg-type]
            work / "stem_music.wav",
            target_duration=dur,
            speech_windows=effective_windows if has_voice else (),
            duck_level=duck_level,
            swell_level=swell_level,
            apply_lpf=apply_lpf and has_voice,
            lpf_hz=lpf_hz,
        )

    premaster_wav = work / "premaster_mix.wav"
    if voice_wav and music_wav:
        ffmpeg = get_ffmpeg_path()
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(voice_wav),
            "-i",
            str(music_wav),
            "-filter_complex",
            "[0:a][1:a]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[aout]",
            "-map",
            "[aout]",
            "-t",
            f"{dur:.3f}",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_f32le",
            str(premaster_wav),
        ]
        run_subprocess(cmd, check=True, timeout=180.0)
        mode = "voice_plus_ducked_music"
    elif voice_wav:
        premaster_wav = voice_wav
        mode = "voice_only"
    else:
        premaster_wav = music_wav  # type: ignore[assignment]
        mode = "music_only"

    codec = "aac" if out.suffix.lower() in {".m4a", ".aac", ".mp4"} else "pcm_s16le"
    normalize_master_audio(
        premaster_wav,
        out,
        target_lufs=target_lufs,
        target_tp=-1.2,
        target_lra=7.0,
        target_duration=dur,
        codec=codec,
    )
    return {
        "output_path": str(out),
        "mode": mode,
        "has_voice": has_voice,
        "has_music": has_music,
        "target_lufs": target_lufs,
        "duck_level": duck_level if (has_voice and has_music) else None,
        "lpf_hz": lpf_hz if (apply_lpf and has_voice and has_music) else None,
        "voice_speed": voice_speed if has_voice else 1.0,
    }
