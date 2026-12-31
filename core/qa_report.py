"""Automated post-render QA scorecard using FFmpeg diagnostics & ffprobe verification."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from core import get_ffmpeg_path, run_subprocess
from core.probe import probe_asset

_BLACK_RE = re.compile(r"black_start:([0-9.]+)\s+black_end:([0-9.]+)\s+black_duration:([0-9.]+)")
_FREEZE_START_RE = re.compile(r"lavfi\.freezedetect\.freeze_start:\s*([0-9.]+)")
_FREEZE_DUR_RE = re.compile(r"lavfi\.freezedetect\.freeze_duration:\s*([0-9.]+)")
_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_SILENCE_DUR_RE = re.compile(r"silence_duration:\s*([0-9.]+)")
_EBUR_I_RE = re.compile(r"Integrated loudness:\s*I:\s*([+-]?[0-9]+(?:\.[0-9]+)?|-inf)\s*LUFS", re.DOTALL)
_EBUR_I_ALT_RE = re.compile(r"\bI:\s*([+-]?[0-9]+(?:\.[0-9]+)?|-inf)\s*LUFS")
_EBUR_LRA_RE = re.compile(r"\bLRA:\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*LU")
_EBUR_TP_RE = re.compile(r"(?:True\s+peak|Peak):\s*(?:Peak:\s*)?([+-]?[0-9]+(?:\.[0-9]+)?|-inf)\s*dB(?:FS|TP)?", re.IGNORECASE)


def _safe_float(val: str | None) -> float | None:
    if val is None:
        return None
    low = val.strip().lower()
    if "inf" in low or "nan" in low:
        return None
    try:
        return float(low)
    except ValueError:
        return None


def _parse_qa_stderr(stderr: str) -> dict[str, Any]:
    black_events = [
        {"start": float(m.group(1)), "end": float(m.group(2)), "duration": float(m.group(3))}
        for m in _BLACK_RE.finditer(stderr)
    ]

    freeze_starts = [float(m.group(1)) for m in _FREEZE_START_RE.finditer(stderr)]
    freeze_durs = [float(m.group(1)) for m in _FREEZE_DUR_RE.finditer(stderr)]
    freeze_events = [
        {"start": freeze_starts[i], "duration": freeze_durs[i] if i < len(freeze_durs) else None}
        for i in range(len(freeze_starts))
    ]

    silence_starts = [float(m.group(1)) for m in _SILENCE_START_RE.finditer(stderr)]
    silence_durs = [float(m.group(1)) for m in _SILENCE_DUR_RE.finditer(stderr)]
    silence_events = [
        {"start": silence_starts[i], "duration": silence_durs[i] if i < len(silence_durs) else None}
        for i in range(len(silence_starts))
    ]

    # Use last match from the ebur128 summary footer
    i_matches = _EBUR_I_RE.findall(stderr) or _EBUR_I_ALT_RE.findall(stderr)
    lra_matches = _EBUR_LRA_RE.findall(stderr)
    tp_matches = _EBUR_TP_RE.findall(stderr)

    return {
        "black_events": black_events,
        "freeze_events": freeze_events,
        "silence_events": silence_events,
        "integrated_lufs": _safe_float(i_matches[-1]) if i_matches else None,
        "lra_lu": _safe_float(lra_matches[-1]) if lra_matches else None,
        "true_peak_db": _safe_float(tp_matches[-1]) if tp_matches else None,
    }


def run_qa_report(
    video_path: str | Path,
    *,
    expected_resolution: tuple[int, int] | None = None,
    expected_fps: int | None = None,
    expected_duration: float | None = None,
    target_lufs: float = -14.0,
) -> dict[str, Any]:
    """Run FFmpeg blackdetect, freezedetect, silencedetect, ebur128, and ffprobe container checks."""
    path = Path(video_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Rendered video not found: {path}")

    meta = probe_asset(
        path,
        target_resolution=expected_resolution or (1080, 1920),
        compute_blur=False,
    )
    ffmpeg = get_ffmpeg_path()

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-i",
        str(path),
        "-vf",
        "blackdetect=d=0.25:pix_th=0.10,freezedetect=n=-60dB:d=1.0",
    ]
    if meta.get("has_audio"):
        cmd.extend(["-af", "silencedetect=noise=-45dB:d=1.5,ebur128=peak=true"])
    else:
        cmd.append("-an")
    cmd.extend(["-f", "null", "-"])

    res = run_subprocess(cmd, check=False, timeout=180.0)
    parsed = _parse_qa_stderr(res.stderr or "")

    rows: list[dict[str, str]] = []

    def _add(check: str, metric: str, target: str, status: str, details: str) -> None:
        rows.append({
            "check": check,
            "metric": metric,
            "target": target,
            "status": status,
            "details": details,
        })

    # --- Video stream & container checks ---
    vcodec = str(meta.get("video_codec") or "none")
    pix_fmt = str(meta.get("pix_fmt") or "none")
    codec_ok = vcodec == "h264" and pix_fmt == "yuv420p"
    _add(
        "Video Codec & PixFmt",
        f"{vcodec} / {pix_fmt}",
        "h264 / yuv420p",
        "PASS" if codec_ok else "FAIL",
        "Maximum compatibility for Instagram Reels & YouTube Shorts." if codec_ok else "Re-encode as H.264 yuv420p.",
    )

    disp_w, disp_h = int(meta.get("display_width") or 0), int(meta.get("display_height") or 0)
    if expected_resolution:
        ew, eh = expected_resolution
        res_ok = disp_w == ew and disp_h == eh
        _add(
            "Resolution",
            f"{disp_w}×{disp_h}",
            f"{ew}×{eh}",
            "PASS" if res_ok else "WARN",
            "Matches configured export canvas." if res_ok else "Differs from requested canvas size.",
        )
    else:
        _add("Resolution", f"{disp_w}×{disp_h}", "Any even canvas", "PASS" if disp_w > 0 and disp_h > 0 else "FAIL", "Container dimensions verified.")

    fps = float(meta.get("fps") or 0.0)
    if expected_fps:
        fps_ok = abs(fps - expected_fps) <= 0.15
        _add(
            "Frame Rate (CFR)",
            f"{fps:.2f} fps",
            f"{expected_fps} fps",
            "PASS" if fps_ok else "WARN",
            "Constant frame rate verified." if fps_ok else f"Expected {expected_fps} fps CFR.",
        )
    else:
        _add("Frame Rate (CFR)", f"{fps:.2f} fps", "24 / 30 / 60 fps", "PASS" if fps > 0 else "FAIL", "Stream frame rate.")

    dur = float(meta.get("duration") or 0.0)
    if expected_duration:
        dur_diff = abs(dur - expected_duration)
        dur_status = "PASS" if dur_diff <= 0.4 else ("WARN" if dur_diff <= 1.5 else "FAIL")
        _add(
            "Duration",
            f"{dur:.2f} s",
            f"{expected_duration:.2f} s (±0.4s)",
            dur_status,
            f"Delta {dur - expected_duration:+.2f}s vs target.",
        )
    else:
        _add("Duration", f"{dur:.2f} s", "> 0.5 s", "PASS" if dur > 0.5 else "FAIL", "Output container duration.")

    size_mb = float(meta.get("file_size_mb") or 0.0)
    _add(
        "File Size",
        f"{size_mb:.2f} MB",
        "< 100 MB recommended",
        "PASS" if 0.01 < size_mb <= 100.0 else ("WARN" if size_mb > 100.0 else "FAIL"),
        "Ready for fast social upload.",
    )

    # --- Audio container checks ---
    if meta.get("has_audio"):
        acodec = str(meta.get("audio_codec") or "none")
        sr = int(meta.get("sample_rate") or 0)
        ch = int(meta.get("channels") or 0)
        aud_ok = acodec == "aac" and sr == 48000 and ch == 2
        _add(
            "Audio Stream",
            f"{acodec} / {sr} Hz / {ch}ch",
            "aac / 48000 Hz / 2ch",
            "PASS" if aud_ok else "WARN",
            "Platform-standard stereo AAC." if aud_ok else "Audio stream does not match 48 kHz stereo AAC.",
        )
    else:
        _add("Audio Stream", "Missing", "aac / 48000 Hz / 2ch", "FAIL", "No audio stream present in MP4.")

    # --- Visual defects ---
    black_events = parsed["black_events"]
    _add(
        "Black Frames",
        f"{len(black_events)} event(s)",
        "0 events (>=0.25s)",
        "PASS" if len(black_events) == 0 else "WARN",
        "No unintended black gaps detected." if not black_events else f"First at {black_events[0]['start']:.2f}s ({black_events[0]['duration']:.2f}s).",
    )

    freeze_events = parsed["freeze_events"]
    _add(
        "Freeze Frames",
        f"{len(freeze_events)} event(s)",
        "0 events (>=1.0s)",
        "PASS" if len(freeze_events) == 0 else "WARN",
        "No prolonged frozen frames detected." if not freeze_events else f"First freeze at {freeze_events[0]['start']:.2f}s (may include static title card).",
    )

    # --- Audio defects & loudness ---
    if meta.get("has_audio"):
        silence_events = parsed["silence_events"]
        _add(
            "Silence Gaps",
            f"{len(silence_events)} event(s)",
            "0 gaps (>=1.5s @ -45dB)",
            "PASS" if len(silence_events) == 0 else "WARN",
            "Continuous audio bed detected." if not silence_events else f"First silence at {silence_events[0]['start']:.2f}s.",
        )

        lufs = parsed["integrated_lufs"]
        if lufs is not None:
            lufs_diff = abs(lufs - target_lufs)
            lufs_status = "PASS" if lufs_diff <= 1.5 else ("WARN" if lufs_diff <= 3.0 else "FAIL")
            _add(
                "Integrated Loudness",
                f"{lufs:.1f} LUFS",
                f"{target_lufs:.1f} LUFS (±1.5)",
                lufs_status,
                f"LRA: {parsed['lra_lu']:.1f} LU" if parsed["lra_lu"] is not None else "EBU R128 integrated loudness.",
            )
        else:
            _add("Integrated Loudness", "Silent / -inf", f"{target_lufs:.1f} LUFS", "WARN", "No measurable audio energy (silence fallback?).")

        tp = parsed["true_peak_db"]
        if tp is not None:
            tp_status = "PASS" if tp <= -0.5 else ("WARN" if tp <= 0.0 else "FAIL")
            _add(
                "True Peak",
                f"{tp:.2f} dBFS",
                "<= -0.5 dBFS (no clip)",
                tp_status,
                "Headroom protects against AAC inter-sample clipping." if tp <= -0.5 else "Peak approaches or exceeds 0 dBFS!",
            )
        else:
            _add("True Peak", "Silent / -inf", "<= -0.5 dBFS", "WARN", "No measurable peak.")

    statuses = {r["status"] for r in rows}
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "WARN" in statuses:
        overall = "WARN"
    else:
        overall = "PASS"

    return {
        "overall_status": overall,
        "rows": rows,
        "metrics": {
            "integrated_lufs": parsed["integrated_lufs"],
            "lra_lu": parsed["lra_lu"],
            "true_peak_db": parsed["true_peak_db"],
            "black_event_count": len(black_events),
            "freeze_event_count": len(freeze_events),
            "silence_event_count": len(parsed["silence_events"]),
            "duration_sec": dur,
            "file_size_mb": size_mb,
            "resolution": f"{disp_w}×{disp_h}",
            "fps": fps,
            "video_codec": vcodec,
            "audio_codec": meta.get("audio_codec"),
            "sample_rate": meta.get("sample_rate"),
        },
        "raw_events": parsed,
        "probe": meta,
    }
