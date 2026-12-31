"""Deterministic FFmpeg audio spine extraction, real music ducking, and LUFS mastering."""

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

    Music holds at `swell_level` (0.65) during Act 1 hook / Act 3 outro and smoothly
    ducks to `duck_level` (default 0.12) under Act 2 speech windows.
    """
    duck = clamp(float(duck_level), 0.02, 1.0)
    swell = clamp(float(swell_level), duck, 1.0)
    merged = _merge_windows(speech_windows, duration)
    if not merged:
        return f"{swell:.4f}"

    diff = swell - duck
    expr = f"{swell:.4f}"

    for s, e in reversed(merged):
        expr = f"if(between(t,{s:.3f},{e:.3f}),{duck:.4f},{expr})"
        if s > 0.05 and ramp_down_sec > 0.01:
            rs = max(0.0, s - ramp_down_sec)
            span = max(0.001, s - rs)
            ramp_expr = f"({swell:.4f}-{diff:.4f}*(t-{rs:.3f})/{span:.3f})"
            expr = f"if(between(t,{rs:.3f},{s:.3f}),{ramp_expr},{expr})"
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


def extract_master_voice_spine(
    input_path: str | Path,
    output_wav: str | Path,
    *,
    trim_start: float = 0.0,
    trim_end: float | None = None,
    speed_factor: float = 1.0,
    fit_duration: float | None = None,
    start_offset: float = 0.0,
    target_total_duration: float | None = None,
    voice_lufs: float = -15.0,
) -> Path:
    """Extract ONE continuous trimmed, pitch-preserved A-Roll audio spine (`master_voice.wav`).

    Strictly decouples speaker narration from visual B-roll cutaways so speech never cuts
    mid-sentence and muted B-roll chatter never leaks into the track.
    """
    ffmpeg = get_ffmpeg_path()
    out = Path(output_wav)
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = max(0.0, float(trim_start))
    trim_len: float | None = None
    if trim_end is not None and float(trim_end) > t0 + 0.05:
        trim_len = float(trim_end) - t0

    # Derive speed factor automatically only if requested via fit_duration and caller passed 1.0
    effective_speed = float(speed_factor)
    if fit_duration is not None and fit_duration > 0.2 and trim_len is not None and abs(effective_speed - 1.0) < 0.005:
        effective_speed = clamp(trim_len / float(fit_duration), 0.5, 2.0)

    # Step 1: Trim + pitch-preserving speed + -15 LUFS norm to exact speech duration
    norm_voice_wav = out.with_name(f"._{out.stem}_norm.wav") if (start_offset > 0.005 or (target_total_duration and target_total_duration > 0.2)) else out
    filters: list[str] = []
    if trim_len is not None:
        filters.append(f"atrim=start={t0:.3f}:duration={trim_len:.3f}")
    elif t0 > 0.01:
        filters.append(f"atrim=start={t0:.3f}")
    filters.append("asetpts=PTS-STARTPTS")

    filters.extend(build_atempo_chain(effective_speed))
    filters.append(f"loudnorm=I={voice_lufs:.1f}:TP=-1.5:LRA=9")
    filters.append("aresample=48000")
    filters.append("aformat=sample_fmts=fltp:channel_layouts=stereo")
    filters.append("asetpts=PTS-STARTPTS")

    if fit_duration is not None and fit_duration > 0.2:
        filters.append(f"apad=whole_dur={float(fit_duration):.3f}")
        filters.append(f"atrim=0:{float(fit_duration):.3f}")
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
        str(norm_voice_wav),
    ]
    run_subprocess(cmd, check=True, timeout=180.0)

    if norm_voice_wav == out:
        return out

    # Step 2: Sample-accurate Act 1 lead-in silence + voice + Act 3 tail silence via concat
    try:
        lead_dur = max(0.0, float(start_offset))
        total_dur = float(target_total_duration) if (target_total_duration is not None and target_total_duration > 0.2) else None
        fc_inputs: list[str] = []
        fc_parts: list[str] = []
        labels: list[str] = []
        inp_idx = 0

        if lead_dur > 0.005:
            fc_inputs.extend(["-f", "lavfi", "-t", f"{lead_dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo"])
            fc_parts.append(f"[{inp_idx}:a]aformat=sample_fmts=fltp:channel_layouts=stereo[s_lead]")
            labels.append("[s_lead]")
            inp_idx += 1

        fc_inputs.extend(["-i", str(norm_voice_wav)])
        fc_parts.append(f"[{inp_idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[s_voice]")
        labels.append("[s_voice]")
        inp_idx += 1

        if total_dur is not None:
            fc_inputs.extend(["-f", "lavfi", "-t", f"{total_dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo"])
            fc_parts.append(f"[{inp_idx}:a]aformat=sample_fmts=fltp:channel_layouts=stereo[s_tail]")
            labels.append("[s_tail]")
            inp_idx += 1

        joined_dur_trim = f",atrim=0:{total_dur:.3f},asetpts=PTS-STARTPTS" if total_dur is not None else ""
        fc_parts.append(f"{''.join(labels)}concat=n={len(labels)}:v=0:a=1{joined_dur_trim}[aout]")

        place_cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            *fc_inputs,
            "-filter_complex",
            ";".join(fc_parts),
            "-map",
            "[aout]",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_f32le",
            str(out),
        ]
        run_subprocess(place_cmd, check=True, timeout=180.0)
    finally:
        norm_voice_wav.unlink(missing_ok=True)
    return out


def process_voice_stem(
    input_path: str | Path,
    output_wav: str | Path,
    *,
    speed_factor: float = 1.0,
    target_duration: float | None = None,
    start_offset: float = 0.0,
    voice_lufs: float = -15.0,
    trim_start: float = 0.0,
    trim_end: float | None = None,
) -> Path:
    """Backward-compatible wrapper delegating to `extract_master_voice_spine`."""
    return extract_master_voice_spine(
        input_path,
        output_wav,
        trim_start=trim_start,
        trim_end=trim_end,
        speed_factor=speed_factor,
        start_offset=start_offset,
        target_total_duration=target_duration,
        voice_lufs=voice_lufs,
    )


def _measure_loudnorm(
    input_path: Path,
    target_lufs: float,
    target_tp: float = -1.2,
    target_lra: float = 7.0,
) -> dict[str, Any] | None:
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

    # Safety true-peak ceiling at -1.2 dBFS (linear ~0.87) keeps AAC inter-sample peaks <= -1.0 dBFS
    filters = [
        ln_filter,
        "aresample=48000",
        "alimiter=limit=0.87:attack=5:release=50:level=false",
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
    voice_trim_start: float = 0.0,
    voice_trim_end: float | None = None,
    voice_start_offset: float = 0.0,
    voice_fit_duration: float | None = None,
    voice_speed: float = 1.0,
    duck_level: float = 0.12,
    swell_level: float = 0.65,
    apply_lpf: bool = True,
    lpf_hz: int = 1400,
    fade_in_sec: float = 0.5,
    fade_out_sec: float = 1.1,
    target_lufs: float = -14.0,
) -> dict[str, Any]:
    """Mix continuous voice spine + mandatory ducked music bed via FFmpeg filter_complex.

    - When both `voice_path` and `music_path` are present, routes `music_path` directly
      into a single explicit `filter_complex` chain applying `lowpass=f=1400` under speech,
      ducking smoothly to `0.12`, swelling to `0.65` during intro/outro, and mixing with
      the normalized `-15 LUFS` voice spine.
    - When only `voice_path` is present, cleanly masters the voice spine alone.
    - When only `music_path` is present, loops/fades/normalizes music at `swell_level`.
    - Final pass applies 2-pass `loudnorm=I={target_lufs}:TP=-1.2:LRA=7` at 48 kHz stereo.
    """
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out = Path(output_path)
    dur = max(0.5, float(target_duration))
    ffmpeg = get_ffmpeg_path()

    has_voice = bool(voice_path and Path(voice_path).is_file())
    has_music = bool(music_path and Path(music_path).is_file())

    if not has_voice and not has_music:
        create_silence_track(out, dur)
        return {
            "output_path": str(out),
            "mode": "silence_fallback",
            "has_voice": False,
            "has_music": False,
            "music_wired_in_filter_complex": False,
            "target_lufs": target_lufs,
        }

    voice_wav: Path | None = None
    if has_voice:
        voice_wav = extract_master_voice_spine(
            voice_path,  # type: ignore[arg-type]
            work / "master_voice.wav",
            trim_start=voice_trim_start,
            trim_end=voice_trim_end,
            speed_factor=voice_speed,
            fit_duration=voice_fit_duration,
            start_offset=voice_start_offset,
            target_total_duration=dur,
            voice_lufs=-15.0,
        )

    effective_windows = _merge_windows(
        list(speech_windows) if speech_windows else ([(max(0.0, voice_start_offset), dur)] if has_voice else []),
        dur,
    )

    fade_in = min(fade_in_sec, dur * 0.20)
    fade_out = min(fade_out_sec, dur * 0.25)
    fade_out_start = max(0.0, dur - fade_out)

    # Pre-normalize music into a clean 48 kHz WAV first so `loudnorm`'s lookahead buffer
    # never shifts `t` inside the downstream `lowpass:enable` and `volume:eval=frame` chain.
    music_input_for_mix: Path | None = None
    if has_music:
        music_norm_wav = work / "music_norm.wav"
        norm_cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-stream_loop",
            "-1",
            "-i",
            str(music_path),
            "-vn",
            "-t",
            f"{dur:.3f}",
            "-af",
            (
                f"atrim=0:{dur:.3f},asetpts=PTS-STARTPTS,"
                "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                "loudnorm=I=-16.0:TP=-1.5:LRA=9,"
                "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"apad=whole_dur={dur:.3f},atrim=0:{dur:.3f},asetpts=PTS-STARTPTS"
            ),
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_f32le",
            str(music_norm_wav),
        ]
        run_subprocess(norm_cmd, check=True, timeout=180.0)
        music_input_for_mix = music_norm_wav

    music_chain_parts: list[str] = [
        f"atrim=0:{dur:.3f}",
        "asetpts=PTS-STARTPTS",
        "aresample=48000",
        "aformat=sample_fmts=fltp:channel_layouts=stereo",
    ]
    if has_voice and apply_lpf and effective_windows:
        freq = int(clamp(lpf_hz, 400, 12000))
        enable_expr = _build_enable_expr(effective_windows)
        music_chain_parts.append(f"lowpass=f={freq}:enable='{enable_expr}'")

    duck_expr = build_ducking_expression(
        effective_windows if has_voice else (),
        duration=dur,
        duck_level=duck_level,
        swell_level=swell_level,
    )
    music_chain_parts.append(f"volume='{duck_expr}':eval=frame")
    if fade_in > 0.05:
        music_chain_parts.append(f"afade=t=in:st=0:d={fade_in:.3f}")
    if fade_out > 0.05:
        music_chain_parts.append(f"afade=t=out:st={fade_out_start:.3f}:d={fade_out:.3f}")

    music_chain = ",".join(music_chain_parts)
    premaster_wav = work / "premaster_mix.wav"
    filter_complex_used = ""

    if has_voice and has_music and voice_wav is not None and music_input_for_mix is not None:
        filter_complex_used = (
            f"[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[voice];"
            f"[1:a]{music_chain}[music];"
            f"[voice][music]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[aout]"
        )
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(voice_wav),
            "-i",
            str(music_input_for_mix),
            "-filter_complex",
            filter_complex_used,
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
        music_wired = True
    elif has_music and music_input_for_mix is not None:
        filter_complex_used = f"[0:a]{music_chain}[aout]"
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(music_input_for_mix),
            "-filter_complex",
            filter_complex_used,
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
        mode = "music_only"
        music_wired = True
    else:
        premaster_wav = voice_wav  # type: ignore[assignment]
        mode = "voice_only"
        music_wired = False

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
        "music_wired_in_filter_complex": music_wired,
        "music_file": Path(music_path).name if has_music else None,
        "voice_file": Path(voice_path).name if has_voice else None,
        "target_lufs": target_lufs,
        "duck_level": duck_level if (has_voice and has_music) else None,
        "swell_level": swell_level if has_music else None,
        "lpf_hz": lpf_hz if (apply_lpf and has_voice and has_music) else None,
        "voice_speed": voice_speed if has_voice else 1.0,
        "speech_windows": [(round(s, 2), round(e, 2)) for s, e in effective_windows],
        "filter_complex_summary": filter_complex_used[:400],
    }
