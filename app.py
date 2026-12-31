"""AutoReel Studio v2.0 — AI Story Director & Multi-Track FFmpeg Reel Studio."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack
import pandas as pd
import streamlit as st

from core import (
    DEFAULT_BG_HEX,
    DEFAULT_PRIMARY_ACCENT,
    OUT_DIR,
    RESOLUTION_PRESETS,
    TEMP_DIR,
    cleanup_directory_contents,
    ensure_runtime_dirs,
    get_ffmpeg_path,
    get_ffprobe_path,
    safe_zone_for_resolution,
)
from core.ai_director import (
    extract_video_keyframes,
    generate_edit_plan,
    inspect_media_deep,
    make_photo_thumbnail,
    plan_to_json,
    validate_edit_plan,
)
from core.caption_engine import (
    CAPTION_COLUMNS,
    discover_fonts,
    has_faster_whisper,
    load_whisper_model,
    normalize_caption_rows,
    render_caption_pill,
    render_caption_preview_canvas,
    transcribe_audio_to_cues,
)
from core.composer import RenderConfig, compose_from_edit_plan
from core.probe import probe_asset
from core.qa_report import run_qa_report
from core.reference_analyzer import (
    analyze_multiple_references,
    blueprint_to_json,
    default_style_blueprint,
)

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AutoReel Studio v2.0",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ensure_runtime_dirs()

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }
    .ar-hero {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 65%, #1E293B 100%);
        border: 1px solid rgba(245, 183, 49, 0.32);
        border-radius: 14px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1.1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
    }
    .ar-hero h1 {
        margin: 0;
        font-size: 1.7rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #F8FAFC;
    }
    .ar-hero p {
        margin: 0.25rem 0 0 0;
        font-size: 0.90rem;
        color: #CBD5E1;
    }
    .ar-pill {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        background: rgba(245, 183, 49, 0.14);
        border: 1px solid rgba(245, 183, 49, 0.45);
        color: #F5B731;
        white-space: nowrap;
    }
    .ar-badge-warn {
        display: inline-block;
        background: rgba(245, 158, 11, 0.14);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: #FCD34D;
        border-radius: 6px;
        padding: 0.18rem 0.5rem;
        font-size: 0.77rem;
        margin: 0.12rem 0.25rem 0.12rem 0;
    }
    .ar-badge-info {
        display: inline-block;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.45);
        color: #7DD3FC;
        border-radius: 6px;
        padding: 0.18rem 0.5rem;
        font-size: 0.77rem;
        margin: 0.12rem 0.25rem 0.12rem 0;
    }
    .ar-swatch {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        background: #1E293B;
        border: 1px solid rgba(248, 250, 252, 0.12);
        border-radius: 8px;
        padding: 0.35rem 0.65rem;
        margin-right: 0.45rem;
        margin-bottom: 0.35rem;
        font-size: 0.82rem;
    }
    .ar-swatch-dot {
        width: 14px;
        height: 14px;
        border-radius: 4px;
        border: 1px solid rgba(255, 255, 255, 0.25);
        display: inline-block;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ROLE_LABELS = {
    "auto": "Auto",
    "aroll": "A-Roll (Speaker)",
    "broll": "B-Roll (Muted)",
    "skip": "Skip",
}
SEGMENT_COLUMNS = ["act", "type", "file", "start", "end", "duration", "badge", "bg_media", "media_list"]


# ---------------------------------------------------------------------------
# Cached Resources & Secrets Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _get_cached_whisper(model_size: str) -> Any:
    return load_whisper_model(model_size=model_size)


def _check_runtime_status() -> dict[str, Any]:
    errors: list[str] = []
    try:
        ffmpeg_path = get_ffmpeg_path()
        ffmpeg_ok = bool(ffmpeg_path)
    except RuntimeError as exc:
        ffmpeg_ok = False
        errors.append(str(exc))
    try:
        ffprobe_path = get_ffprobe_path()
        ffprobe_ok = bool(ffprobe_path)
    except RuntimeError as exc:
        ffprobe_ok = False
        errors.append(str(exc))
    fonts = discover_fonts()
    return {
        "ffmpeg": ffmpeg_ok,
        "ffprobe": ffprobe_ok,
        "errors": errors,
        "whisper": has_faster_whisper(),
        "sans_font": fonts["sans_regular"].name if fonts["sans_regular"] else "fallback",
        "serif_font": fonts["serif_italic"].name if fonts["serif_italic"] else "fallback",
    }


def _secret_get(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


# ---------------------------------------------------------------------------
# Session Helpers
# ---------------------------------------------------------------------------
def _init_session() -> None:
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = uuid.uuid4().hex[:10]
    session_dir = TEMP_DIR / f"session_{st.session_state['session_id']}"
    session_dir.mkdir(parents=True, exist_ok=True)
    st.session_state["session_dir"] = str(session_dir)

    st.session_state.setdefault("upload_cache", {})
    st.session_state.setdefault("blueprint", default_style_blueprint())
    st.session_state.setdefault("inspection", None)
    st.session_state.setdefault("edit_plan", None)
    st.session_state.setdefault("director_meta", None)
    st.session_state.setdefault("video_roles", {})
    st.session_state.setdefault("last_render", None)
    st.session_state.setdefault("last_qa", None)
    st.session_state.setdefault("last_plan_path", None)


def _safe_filename(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
    return stem or f"asset_{int(time.time())}"


def _persist_uploaded_file(uploaded_file: Any, subfolder: str) -> Path:
    raw_bytes = uploaded_file.getvalue()
    digest = hashlib.md5(raw_bytes[:65536]).hexdigest()[:8]
    cache_key = f"{subfolder}:{uploaded_file.name}:{len(raw_bytes)}:{digest}"
    cache: dict[str, str] = st.session_state["upload_cache"]
    if cache_key in cache and Path(cache[cache_key]).is_file():
        return Path(cache[cache_key])

    dest_dir = Path(st.session_state["session_dir"]) / subfolder
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{digest}_{_safe_filename(uploaded_file.name)}"
    dest.write_bytes(raw_bytes)
    cache[cache_key] = str(dest)
    return dest


def _persist_uploaded_list(files: list[Any] | None, subfolder: str) -> list[Path]:
    if not files:
        return []
    return [_persist_uploaded_file(f, subfolder) for f in files]


def _segments_to_df(segments: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for seg in segments:
        mlist = seg.get("media_list")
        rows.append({
            "act": int(seg.get("act") or 2),
            "type": str(seg.get("type") or "aroll"),
            "file": str(seg.get("file") or ""),
            "start": float(seg["start"]) if seg.get("start") is not None else None,
            "end": float(seg["end"]) if seg.get("end") is not None else None,
            "duration": float(seg["duration"]) if seg.get("duration") is not None else None,
            "badge": str(seg.get("badge") or ""),
            "bg_media": str(seg.get("bg_media") or ""),
            "media_list": ", ".join(mlist) if isinstance(mlist, list) else str(mlist or ""),
        })
    return pd.DataFrame(rows, columns=SEGMENT_COLUMNS)


def _df_to_segments(df: pd.DataFrame) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for row in df.to_dict("records"):
        seg_type = str(row.get("type") or "").strip().lower()
        if not seg_type:
            continue
        act = int(row.get("act") or 2) if pd.notna(row.get("act")) else 2
        if seg_type == "hook_title":
            segments.append({
                "act": 1,
                "type": "hook_title",
                "bg_media": str(row.get("bg_media") or "").strip(),
                "duration": float(row["duration"]) if pd.notna(row.get("duration")) else 2.5,
            })
        elif seg_type == "beat_collage":
            raw_list = str(row.get("media_list") or "").strip()
            mlist = [x.strip() for x in raw_list.split(",") if x.strip()]
            segments.append({
                "act": 1,
                "type": "beat_collage",
                "media_list": mlist,
                "duration": float(row["duration"]) if pd.notna(row.get("duration")) else 4.0,
            })
        elif seg_type in {"aroll", "broll_muted", "broll"}:
            item: dict[str, Any] = {
                "act": act,
                "type": "broll_muted" if seg_type in {"broll_muted", "broll"} else "aroll",
                "file": str(row.get("file") or "").strip(),
                "start": float(row["start"]) if pd.notna(row.get("start")) else 0.0,
                "end": float(row["end"]) if pd.notna(row.get("end")) else 5.0,
            }
            badge = str(row.get("badge") or "").strip()
            if badge:
                item["badge"] = badge
            segments.append(item)
        elif seg_type == "photo":
            item = {
                "act": act,
                "type": "photo",
                "file": str(row.get("file") or "").strip(),
                "duration": float(row["duration"]) if pd.notna(row.get("duration")) else 2.5,
            }
            badge = str(row.get("badge") or "").strip()
            if badge:
                item["badge"] = badge
            segments.append(item)
        elif seg_type == "outro_card":
            out_seg: dict[str, Any] = {
                "act": 3,
                "type": "outro_card",
                "duration": float(row["duration"]) if pd.notna(row.get("duration")) else 2.5,
            }
            bg = str(row.get("bg_media") or "").strip()
            if bg:
                out_seg["bg_media"] = bg
            logo_ref = str(row.get("file") or "").strip()
            if logo_ref:
                out_seg["logo"] = logo_ref
            segments.append(out_seg)
    return segments


def _captions_to_df(captions: list[dict[str, Any]]) -> pd.DataFrame:
    rows = [
        {
            "Start (s)": float(c.get("start", 0.0)),
            "End (s)": float(c.get("end", 2.0)),
            "Caption Text": str(c.get("text", "")),
            "Highlight Word": str(c.get("highlight", "")),
        }
        for c in captions
    ]
    return pd.DataFrame(rows, columns=CAPTION_COLUMNS)


def _df_to_captions(df: pd.DataFrame) -> list[dict[str, Any]]:
    cues: list[dict[str, Any]] = []
    for row in df.to_dict("records"):
        txt = str(row.get("Caption Text") or "").strip()
        if not txt:
            continue
        s = float(row["Start (s)"]) if pd.notna(row.get("Start (s)")) else 0.0
        e = float(row["End (s)"]) if pd.notna(row.get("End (s)")) else s + 2.0
        cues.append({
            "start": round(max(0.0, s), 2),
            "end": round(max(s + 0.25, e), 2),
            "text": txt,
            "highlight": str(row.get("Highlight Word") or "").strip(),
        })
    cues.sort(key=lambda c: (c["start"], c["end"]))
    return cues


def _style_qa_status(val: str) -> str:
    if val == "PASS":
        return "color: #4ADE80; font-weight: 700;"
    if val == "WARN":
        return "color: #FCD34D; font-weight: 700;"
    return "color: #F87171; font-weight: 700;"


def _build_media_map(
    video_paths: list[Path],
    photo_paths: list[Path],
    music_path: Path | None,
    voice_path: Path | None,
    logo_path: Path | None,
) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for p in [*video_paths, *photo_paths]:
        mapping[p.name] = p
    if music_path:
        mapping[music_path.name] = music_path
    if voice_path:
        mapping[voice_path.name] = voice_path
    if logo_path:
        mapping[logo_path.name] = logo_path
    return mapping


def _find_preview_backdrop(edit_plan: dict[str, Any] | None, media_map: dict[str, Path], session_dir: Path) -> Path | None:
    if edit_plan:
        for seg in edit_plan.get("timeline_segments") or []:
            bg_name = seg.get("bg_media")
            if bg_name and bg_name in media_map:
                p = media_map[bg_name]
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    return p
                kfs = extract_video_keyframes(p, session_dir / "triage" / "keyframes", duration=2.0, count=1, width=360)
                if kfs:
                    return Path(kfs[0])
    for p in media_map.values():
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            return p
    return None


# ---------------------------------------------------------------------------
# App Header
# ---------------------------------------------------------------------------
_init_session()
with st.spinner("Checking FFmpeg & FFprobe runtime…"):
    rt = _check_runtime_status()
session_dir = Path(st.session_state["session_dir"])

st.markdown(
    f"""
    <div class="ar-hero">
        <div>
            <h1>🎬 AutoReel Studio v2.0</h1>
            <p>AI Story Director · Decoupled Audio Spine · Mandatory Ducked Music (-14 LUFS) · Zero Hardcoded Placeholders</p>
        </div>
        <div style="text-align:right;">
            <span class="ar-pill">{'FFmpeg Ready' if rt['ffmpeg'] and rt['ffprobe'] else 'FFmpeg Missing'}</span><br/>
            <span style="font-size:0.75rem;color:#94A3B8;">Fonts: {rt['sans_font']} · {rt['serif_font']}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not (rt["ffmpeg"] and rt["ffprobe"]):
    detail = "\n\n".join(rt.get("errors") or [])
    st.error(
        "FFmpeg / FFprobe binaries were not detected. On Streamlit Community Cloud, click "
        "**Manage app → Reboot app** so `packages.txt` (`ffmpeg`) installs fresh."
        + (f"\n\nDetails:\n`{detail}`" if detail else "")
    )
    st.stop()

# ---------------------------------------------------------------------------
# 5-Step Human-in-the-Loop Workflow
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1 · Upload & Triage",
    "2 · AI Director Plan",
    "3 · Review & Fine-Tune",
    "4 · Audio & Render",
    "5 · QA & Export",
])

# ===========================================================================
# TAB 1: Upload & Triage
# ===========================================================================
with tab1:
    st.subheader("Upload Raw Media & Triage Quality")
    up_l, up_r = st.columns([1.25, 1.0], gap="large")
    with up_l:
        raw_videos = st.file_uploader(
            "Raw Videos (all speaker A-Roll & cutaway B-Roll clips — assign roles below)",
            type=["mp4", "mov", "mkv", "m4v", "webm"],
            accept_multiple_files=True,
            key="u_videos",
        )
        photo_uploads = st.file_uploader(
            "Photos (Act 1 beat collage, hook/outro blurred backdrop, or photo-only reel)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="u_photos",
        )
    with up_r:
        music_upload = st.file_uploader(
            "Background Music Track (wired into filter_complex with LPF + ducking)",
            type=["mp3", "wav", "m4a", "aac", "ogg", "flac"],
            key="u_music",
        )
        voice_upload = st.file_uploader(
            "Dedicated Voiceover Track (optional — overrides A-Roll speaker audio)",
            type=["mp3", "wav", "m4a", "aac", "ogg", "flac"],
            key="u_voice",
        )
        ref_uploads = st.file_uploader(
            "Reference Reels (optional — upload 1 or more MP4/MOV/MKV to synthesize style)",
            type=["mp4", "mov", "mkv", "m4v", "webm"],
            accept_multiple_files=True,
            key="u_refs",
        )
        logo_upload = st.file_uploader(
            "Brand Logo / Watermark (optional PNG)",
            type=["png", "jpg", "jpeg", "webp"],
            key="u_logo",
        )

    video_paths = _persist_uploaded_list(raw_videos, "videos")
    photo_paths = _persist_uploaded_list(photo_uploads, "photos")
    music_path = _persist_uploaded_file(music_upload, "music") if music_upload else None
    voice_path = _persist_uploaded_file(voice_upload, "voice") if voice_upload else None
    ref_paths = _persist_uploaded_list(ref_uploads, "refs")
    logo_path = _persist_uploaded_file(logo_upload, "logo") if logo_upload else None
    media_map = _build_media_map(video_paths, photo_paths, music_path, voice_path, logo_path)

    REF_MODE_OPTIONS = {
        "blend": "Blend / Average All References",
        "primary_pacing": "Primary Style = Reference #1 + Pacing from All",
    }
    ref_blend_mode = "blend"
    if ref_paths:
        rc1, rc2 = st.columns([1.8, 1.0])
        with rc1:
            ref_blend_mode = st.selectbox(
                "Reference Style Blend Mode",
                options=list(REF_MODE_OPTIONS.keys()),
                format_func=lambda k: REF_MODE_OPTIONS[k],
                key="opt_ref_blend_mode",
            )
        with rc2:
            st.write("")
            if st.button("🎨 Analyze Reference Reels", width="stretch", type="primary"):
                with st.spinner(f"Analyzing {len(ref_paths)} reference reel(s)…"):
                    st.session_state["blueprint"] = analyze_multiple_references(
                        ref_paths,
                        mode=ref_blend_mode,
                        target_duration=float(st.session_state.get("opt_duration", 30)),
                        resolution=RESOLUTION_PRESETS.get(
                            st.session_state.get("opt_res_label", list(RESOLUTION_PRESETS.keys())[1]),
                            (1080, 1920),
                        ),
                        thumbnail_dir=session_dir / "triage" / "ref_thumbs",
                    )
                st.success(f"Synthesized unified Style Blueprint from {len(ref_paths)} reference reel(s).")

    downscale_high_res = st.checkbox(
        "Auto-downscale clips above 1080p before compositing (recommended for Streamlit Cloud RAM)",
        value=True,
        key="opt_downscale",
    )

    current_res_label = st.session_state.get("opt_res_label", list(RESOLUTION_PRESETS.keys())[1])
    current_res = RESOLUTION_PRESETS.get(current_res_label, (1080, 1920))

    st.divider()
    if not (video_paths or photo_paths or music_path or voice_path or ref_paths):
        st.caption("Upload videos, photos, audio, or reference reels above to preview keyframe strips, rotation/blur flags, and assign clip roles.")
    else:
        triage_dir = session_dir / "triage"
        if video_paths:
            st.markdown("#### Video Keyframe Strips & Role Assignment")
            for vp in video_paths:
                meta = probe_asset(vp, target_resolution=current_res)
                kfs = extract_video_keyframes(vp, triage_dir / "keyframes", duration=float(meta.get("duration") or 1.0), count=3, width=320)
                with st.container(border=True):
                    hc1, hc2 = st.columns([2.2, 1.0])
                    with hc1:
                        st.markdown(
                            f"**{vp.name}** · `{meta['display_width']}×{meta['display_height']}` · "
                            f"`{meta['duration']:.2f}s` · `{meta['fps']:.1f} fps` · "
                            f"Audio: `{'Yes' if meta['has_audio'] else 'No'}` · "
                            f"Rotation: `{meta['rotation']}°` · "
                            f"Blur: `{meta['blur_score']:.0f} ({meta['blur_flag']})`" if meta["blur_score"] is not None else
                            f"**{vp.name}** · `{meta['display_width']}×{meta['display_height']}` · `{meta['duration']:.2f}s`"
                        )
                        if meta["warnings"]:
                            badges = [
                                f'<span class="{"ar-badge-warn" if w["level"] == "warn" else "ar-badge-info"}">{w["message"]}</span>'
                                for w in meta["warnings"]
                            ]
                            st.markdown("".join(badges), unsafe_allow_html=True)
                    with hc2:
                        default_role = st.session_state["video_roles"].get(vp.name, "auto")
                        role_keys = list(ROLE_LABELS.keys())
                        chosen_role = st.selectbox(
                            "Role",
                            options=role_keys,
                            index=role_keys.index(default_role) if default_role in role_keys else 0,
                            format_func=lambda k: ROLE_LABELS[k],
                            key=f"role_{vp.name}",
                        )
                        st.session_state["video_roles"][vp.name] = chosen_role
                    if kfs:
                        kcols = st.columns(len(kfs))
                        for col, kf_path in zip(kcols, kfs):
                            col.image(kf_path, width="stretch")

        if photo_paths:
            st.markdown("#### Photo Thumbnails")
            pcols = st.columns(min(5, max(1, len(photo_paths))))
            for idx, pp in enumerate(photo_paths):
                meta = probe_asset(pp, target_resolution=current_res)
                thumb = make_photo_thumbnail(pp, triage_dir / "thumbs", max_side=320)
                with pcols[idx % len(pcols)]:
                    if thumb:
                        st.image(thumb, caption=f"{pp.name} ({meta['display_width']}×{meta['display_height']})", width="stretch")
                    else:
                        st.caption(pp.name)

        if ref_paths:
            st.markdown(f"#### Reference Reels ({len(ref_paths)})")
            analyzed_refs = {
                str(r.get("filename")): r
                for r in (st.session_state["blueprint"].get("references_used") or [])
                if r.get("filename")
            }
            for r_idx, rp in enumerate(ref_paths, start=1):
                rm = probe_asset(rp, target_resolution=current_res, compute_blur=False)
                rinfo = analyzed_refs.get(rp.name)
                rkf = (rinfo or {}).get("thumbnail_path")
                if not (rkf and Path(rkf).is_file()):
                    kfs_r = extract_video_keyframes(rp, triage_dir / "ref_thumbs", duration=float(rm.get("duration") or 1.0), count=1, width=240)
                    rkf = kfs_r[0] if kfs_r else None
                with st.container(border=True):
                    tc_img, tc_meta = st.columns([0.65, 2.35])
                    with tc_img:
                        if rkf and Path(rkf).is_file():
                            st.image(rkf, width="stretch")
                    with tc_meta:
                        role_tag = " · Primary #1" if r_idx == 1 and ref_blend_mode == "primary_pacing" else ""
                        st.markdown(f"**Ref #{r_idx}: {rp.name}{role_tag}** · `{rm['duration']:.2f}s` · `{rm['display_width']}×{rm['display_height']}`")
                        if rinfo:
                            rpal = rinfo.get("palette") or {}
                            st.caption(f"BPM: **{float(rinfo.get('bpm') or 92.0):.1f}** · Avg Shot: **{float(rinfo.get('avg_shot_duration_sec') or 2.5):.2f}s** · Cuts: **{rinfo.get('scene_cut_count', 0)}**")
                            st.markdown(
                                "".join([
                                    f'<span class="ar-swatch"><span class="ar-swatch-dot" style="background:{rpal.get("background_hex", DEFAULT_BG_HEX)};"></span>BG {rpal.get("background_hex", DEFAULT_BG_HEX)}</span>',
                                    f'<span class="ar-swatch"><span class="ar-swatch-dot" style="background:{rpal.get("primary_accent_hex", DEFAULT_PRIMARY_ACCENT)};"></span>Primary {rpal.get("primary_accent_hex", DEFAULT_PRIMARY_ACCENT)}</span>',
                                    f'<span class="ar-swatch"><span class="ar-swatch-dot" style="background:{rpal.get("secondary_accent_hex", "#38BDF8")};"></span>Secondary {rpal.get("secondary_accent_hex", "#38BDF8")}</span>',
                                ]),
                                unsafe_allow_html=True,
                            )
                        else:
                            st.caption("Click **Analyze Reference Reels** above (or **Analyze & Generate Edit Plan** in Tab 2) to extract BPM, cut cadence & color palette.")

        audio_items = [p for p in [music_path, voice_path] if p is not None]
        if audio_items:
            st.markdown("#### Audio Tracks")
            arows = []
            for ap in audio_items:
                am = probe_asset(ap, target_resolution=current_res, compute_blur=False)
                label = "Music Bed" if ap == music_path else "Voiceover"
                arows.append({
                    "Role": label,
                    "File": ap.name,
                    "Duration": f"{am['duration']:.2f}s",
                    "Sample Rate": f"{am['sample_rate']} Hz" if am["sample_rate"] else "—",
                    "Channels": am["channels"] or "—",
                    "Size": f"{am['file_size_mb']:.2f} MB",
                })
            st.dataframe(pd.DataFrame(arows), hide_index=True, width="stretch")


# ===========================================================================
# TAB 2: AI Director Plan
# ===========================================================================
with tab2:
    st.subheader("AI Story Director & Reference Style Analysis")
    st.caption(
        "Inspects ALL uploaded clips (3 keyframes/video + rotation/dark/blur/dead-air defect scan + optional transcript) "
        "and reference BPM/palette BEFORE generating a structured JSON Edit Plan."
    )

    dc1, dc2 = st.columns([1.25, 1.0], gap="large")
    with dc1:
        provider_label = st.selectbox(
            "AI Director Engine",
            options=[
                "Deterministic Fallback (No API Key)",
                "Gemini API (gemini-2.5-flash)",
                "OpenAI-Compatible (Groq / OpenRouter / Ollama)",
            ],
            index=1 if _secret_get("GEMINI_API_KEY") else (2 if _secret_get("OPENAI_API_KEY") else 0),
            key="dir_provider",
        )
        provider_key = "gemini" if provider_label.startswith("Gemini") else ("openai" if provider_label.startswith("OpenAI") else "fallback")

        api_key = ""
        base_url = ""
        model_name = ""
        if provider_key == "gemini":
            api_key = st.text_input(
                "Gemini API Key (or set GEMINI_API_KEY in Streamlit secrets)",
                value=_secret_get("GEMINI_API_KEY"),
                type="password",
                key="dir_gemini_key",
            )
            model_name = st.text_input("Gemini Model", value=_secret_get("GEMINI_MODEL", "gemini-2.5-flash"), key="dir_gemini_model")
        elif provider_key == "openai":
            api_key = st.text_input(
                "API Key (leave blank for local Ollama)",
                value=_secret_get("OPENAI_API_KEY"),
                type="password",
                key="dir_openai_key",
            )
            base_url = st.text_input(
                "Base URL (blank = OpenAI; Groq/OpenRouter/Ollama supported)",
                value=_secret_get("OPENAI_BASE_URL", ""),
                placeholder="https://api.groq.com/openai/v1",
                key="dir_openai_base",
            )
            model_name = st.text_input("Model Name", value=_secret_get("OPENAI_MODEL", "gpt-4o-mini"), key="dir_openai_model")

        user_context = st.text_input(
            "Brief Event / Subject Context (optional — helps ground factual titles)",
            value="",
            placeholder="e.g. Health Camp, Jaipur, 29 Dec 2026",
            key="dir_context",
        )
        pc1, pc2 = st.columns(2)
        with pc1:
            target_duration_plan = st.slider("Planned Target Duration (s)", 8, 90, 30, 1, key="opt_duration")
        with pc2:
            use_whisper_in_plan = st.checkbox(
                "Transcribe speech via faster-whisper (CPU int8) during scan",
                value=False,
                disabled=not rt["whisper"],
                key="dir_run_whisper",
            )
            whisper_size_plan = st.selectbox("Whisper Model", ["tiny", "base"], index=0, disabled=not (rt["whisper"] and use_whisper_in_plan), key="dir_whisper_sz")

    with dc2:
        st.markdown("#### Reference Style Blueprint")
        bp = st.session_state["blueprint"]
        pal = bp.get("palette", {})
        bm1, bm2, bm3 = st.columns(3)
        bm1.metric("BPM", f"{bp.get('bpm', 92.0):.1f}")
        bm2.metric("Beats", f"{len(bp.get('beat_times', []))}")
        bm3.metric("Avg Shot", f"{bp.get('avg_shot_duration_sec', 2.5):.2f}s")
        st.markdown(
            "".join([
                f'<span class="ar-swatch"><span class="ar-swatch-dot" style="background:{pal.get("background_hex", DEFAULT_BG_HEX)};"></span>BG {pal.get("background_hex", DEFAULT_BG_HEX)}</span>',
                f'<span class="ar-swatch"><span class="ar-swatch-dot" style="background:{pal.get("primary_accent_hex", DEFAULT_PRIMARY_ACCENT)};"></span>Accent {pal.get("primary_accent_hex", DEFAULT_PRIMARY_ACCENT)}</span>',
                f'<span class="ar-swatch"><span class="ar-swatch-dot" style="background:{pal.get("secondary_accent_hex", "#38BDF8")};"></span>Secondary {pal.get("secondary_accent_hex", "#38BDF8")}</span>',
            ]),
            unsafe_allow_html=True,
        )
        if st.button("🔄 Refresh Reference Analysis Only", disabled=(not ref_paths and music_path is None), width="stretch"):
            srcs = ref_paths if ref_paths else ([music_path] if music_path else [])
            with st.spinner(f"Analyzing {len(srcs)} reference source(s)…"):
                st.session_state["blueprint"] = analyze_multiple_references(
                    srcs,
                    mode=ref_blend_mode,
                    target_duration=float(target_duration_plan),
                    resolution=current_res,
                    thumbnail_dir=session_dir / "triage" / "ref_thumbs",
                )
            st.success("Unified reference style blueprint updated.")
        st.download_button(
            "⬇ Download Style Blueprint JSON",
            data=blueprint_to_json(st.session_state["blueprint"]),
            file_name="style_blueprint.json",
            mime="application/json",
            width="stretch",
        )

    can_plan = bool(video_paths or photo_paths)
    if st.button("🧠 Analyze & Generate Edit Plan", type="primary", disabled=not can_plan, width="stretch"):
        pbar = st.progress(0.0, text="Inspecting uploaded media…")
        try:
            ref_srcs = ref_paths if ref_paths else ([music_path] if music_path else [])
            if ref_srcs:
                pbar.progress(0.05, text=f"Dissecting style from {len(ref_srcs)} reference source(s)…")
                st.session_state["blueprint"] = analyze_multiple_references(
                    ref_srcs,
                    mode=ref_blend_mode,
                    target_duration=float(target_duration_plan),
                    resolution=current_res,
                    thumbnail_dir=session_dir / "triage" / "ref_thumbs",
                )
            else:
                st.session_state["blueprint"] = analyze_multiple_references(
                    [],
                    mode=ref_blend_mode,
                    target_duration=float(target_duration_plan),
                    resolution=current_res,
                )

            w_model = _get_cached_whisper(whisper_size_plan) if (use_whisper_in_plan and rt["whisper"]) else None
            inspection = inspect_media_deep(
                video_paths=video_paths,
                photo_paths=photo_paths,
                music_path=music_path,
                voice_path=voice_path,
                inspection_dir=session_dir / "director_inspect",
                target_resolution=current_res,
                role_overrides=st.session_state["video_roles"],
                whisper_model=w_model,
                progress_cb=lambda f, m: pbar.progress(min(0.85, 0.1 + f * 0.7), text=m),
            )
            pbar.progress(0.90, text="Drafting validated JSON Edit Plan…")
            plan, dmeta = generate_edit_plan(
                inspection,
                provider=provider_key,
                api_key=api_key,
                base_url=base_url,
                model_name=model_name,
                style_blueprint=st.session_state["blueprint"],
                target_duration=float(target_duration_plan),
                logo_filename=logo_path.name if logo_path else None,
                user_context=user_context,
                duck_volume=float(st.session_state.get("aud_duck", 0.12)),
                swell_volume=float(st.session_state.get("aud_swell", 0.65)),
                lpf_hz=int(st.session_state.get("aud_lpf_hz", 1400)),
            )
            st.session_state["inspection"] = inspection
            st.session_state["edit_plan"] = plan
            st.session_state["director_meta"] = dmeta
            pbar.progress(1.0, text="Edit Plan ready — review & fine-tune in Tab 3!")
            st.success(f"Edit Plan created via **{dmeta['engine_used']}**. Open **3 · Review & Fine-Tune** to inspect or tweak before rendering.")
        except Exception as exc:
            st.error(f"AI Director failed: {exc}")

    # Show defect report & draft plan preview
    insp = st.session_state.get("inspection")
    if insp and insp.get("videos"):
        st.divider()
        st.markdown("#### Automatic Defect & Trim Guard Report")
        drows = []
        for v in insp["videos"]:
            dr = v["defect_report"]
            summary = "; ".join(d["detail"] for d in dr["defects"][:3]) or "Clean"
            drows.append({
                "Video": v["filename"],
                "Role": ROLE_LABELS.get(v["role"], v["role"]),
                "Duration": f"{v['probe']['duration']:.2f}s",
                "Recommended Clean Trim": f"{dr['recommended_trim'][0]:.2f}s – {dr['recommended_trim'][1]:.2f}s",
                "Defects Found": len(dr["defects"]),
                "Details": summary,
            })
        st.dataframe(pd.DataFrame(drows), hide_index=True, width="stretch")

    if st.session_state.get("edit_plan"):
        dmeta = st.session_state.get("director_meta") or {}
        for n in dmeta.get("notes") or []:
            st.caption(f"• {n}")
        with st.expander("Preview Generated JSON Edit Plan", expanded=True):
            st.json(st.session_state["edit_plan"])
        st.download_button(
            "⬇ Download Draft Edit Plan JSON",
            data=plan_to_json(st.session_state["edit_plan"]),
            file_name="edit_plan_draft.json",
            mime="application/json",
            width="stretch",
        )


# ===========================================================================
# TAB 3: Review & Fine-Tune
# ===========================================================================
with tab3:
    st.subheader("Review & Fine-Tune Edit Plan Before Rendering")
    plan = st.session_state.get("edit_plan")
    if not plan:
        st.info("Generate an Edit Plan in **2 · AI Director Plan** first so you can review and adjust titles, trims, and Hinglish captions here.")
    else:
        bp = st.session_state["blueprint"]
        accent_hex = bp.get("palette", {}).get("primary_accent_hex", DEFAULT_PRIMARY_ACCENT)
        bg_hex = bp.get("palette", {}).get("background_hex", DEFAULT_BG_HEX)
        current_res_label = st.session_state.get("opt_res_label", list(RESOLUTION_PRESETS.keys())[1])
        preview_res = RESOLUTION_PRESETS.get(current_res_label, (1080, 1920))

        st.markdown("#### Titles & Credits (Derived from Uploaded Content)")
        tc1, tc2 = st.columns(2, gap="large")
        with tc1:
            e_project_title = st.text_input("Project Title", value=str(plan.get("project_title") or ""), key="ed_proj_title")
            e_event_meta = st.text_input("Event Date / Location (eyebrow)", value=str(plan.get("event_date_location") or ""), key="ed_event_meta")
            e_hook_head = st.text_input("Act 1 Hook Headline (Serif Italic)", value=str(plan.get("hook_headline") or ""), key="ed_hook_head")
            e_hook_sub = st.text_input("Act 1 Hook Subline", value=str(plan.get("hook_subline") or ""), key="ed_hook_sub")
        with tc2:
            e_outro_head = st.text_input("Act 3 Outro Headline", value=str(plan.get("outro_headline") or ""), key="ed_outro_head")
            e_outro_sub = st.text_input("Act 3 Outro Subline", value=str(plan.get("outro_subline") or ""), key="ed_outro_sub")
            e_credits = st.text_input("Credits / Sponsors Line", value=str(plan.get("credits_line") or ""), key="ed_credits")

        st.markdown("#### Master A-Roll Audio Spine (Continuous Across Act 2)")
        spine = plan.get("master_audio_spine") or {}
        audio_choices = [p.name for p in video_paths] + ([voice_path.name] if voice_path else [])
        cur_src = spine.get("source_file") if spine.get("source_file") in audio_choices else (audio_choices[0] if audio_choices else "")
        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            e_spine_src = st.selectbox("Spine Source File", options=audio_choices or [""], index=audio_choices.index(cur_src) if cur_src in audio_choices else 0, key="ed_spine_src")
        with sc2:
            e_trim_start = st.number_input("Trim Start (s)", min_value=0.0, value=float(spine.get("trim_start") or 0.0), step=0.1, key="ed_spine_s")
        with sc3:
            e_trim_end = st.number_input("Trim End (s)", min_value=0.5, value=max(0.5, float(spine.get("trim_end") or 10.0)), step=0.1, key="ed_spine_e")
        with sc4:
            e_speed = st.number_input("Speed Factor (atempo)", min_value=0.5, max_value=2.0, value=float(spine.get("speed_factor") or 1.0), step=0.02, key="ed_spine_spd")

        st.markdown("#### Timeline Segments (Reorder, Trim, Mute Cutaways & Badges)")
        edited_seg_df = st.data_editor(
            _segments_to_df(plan.get("timeline_segments") or []),
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            column_config={
                "act": st.column_config.NumberColumn("Act", min_value=1, max_value=3, step=1),
                "type": st.column_config.SelectboxColumn("Type", options=["hook_title", "beat_collage", "aroll", "broll_muted", "photo", "outro_card"]),
                "file": st.column_config.TextColumn("File"),
                "start": st.column_config.NumberColumn("Start (s)", format="%.2f"),
                "end": st.column_config.NumberColumn("End (s)", format="%.2f"),
                "duration": st.column_config.NumberColumn("Duration (s)", format="%.2f"),
                "badge": st.column_config.TextColumn("Badge"),
                "bg_media": st.column_config.TextColumn("Backdrop Media"),
                "media_list": st.column_config.TextColumn("Collage Photos (comma-sep)"),
            },
            key="ed_segments",
        )

        st.divider()
        st.markdown("#### Hinglish Caption Pills & Live Safe-Zone Preview")
        cap_btn_col, _ = st.columns([1.2, 2.0])
        with cap_btn_col:
            if st.button("🎙 Auto-Transcribe Spine Audio into Captions", disabled=(not rt["whisper"] or not e_spine_src or e_spine_src not in media_map), width="stretch"):
                with st.spinner(f"Transcribing {e_spine_src} (CPU int8)…"):
                    try:
                        model = _get_cached_whisper("tiny")
                        cues = transcribe_audio_to_cues(media_map[e_spine_src], model=model)
                        plan["captions"] = [
                            {"start": c["Start (s)"], "end": c["End (s)"], "text": c["Caption Text"], "highlight": c["Highlight Word"]}
                            for c in cues
                        ]
                        st.session_state["edit_plan"] = plan
                        st.success(f"Loaded {len(cues)} cue(s). Review Romanized Hinglish wording below.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Transcription error: {exc}")

        cap_l, cap_r = st.columns([1.45, 0.75], gap="large")
        with cap_l:
            edited_cap_df = st.data_editor(
                _captions_to_df(plan.get("captions") or []),
                num_rows="dynamic",
                hide_index=True,
                width="stretch",
                column_config={
                    "Start (s)": st.column_config.NumberColumn("Start (s)", min_value=0.0, max_value=180.0, step=0.1, format="%.2f"),
                    "End (s)": st.column_config.NumberColumn("End (s)", min_value=0.2, max_value=180.0, step=0.1, format="%.2f"),
                    "Caption Text": st.column_config.TextColumn("Caption Text (max 2 lines rec.)", width="large"),
                    "Highlight Word": st.column_config.TextColumn("Highlight Word", width="medium"),
                },
                key="ed_captions",
            )
            zone = safe_zone_for_resolution(*preview_res)
            st.caption(f"Safe zone ({preview_res[0]}×{preview_res[1]}): `x = {zone['x_min']}–{zone['x_max']} px`, `y = {zone['y_min']}–{zone['y_max']} px`")

        with cap_r:
            live_cues = _df_to_captions(edited_cap_df)
            if live_cues:
                sample = live_cues[0]
                pill_img, _ = render_caption_pill(
                    sample["text"],
                    highlight_word=sample["highlight"],
                    resolution=preview_res,
                    accent_hex=accent_hex,
                )
                st.image(pill_img, caption="RGBA Pill Preview")
                bg_prev = _find_preview_backdrop(plan, media_map, session_dir)
                canvas_img = render_caption_preview_canvas(
                    sample["text"],
                    highlight_word=sample["highlight"],
                    resolution=preview_res,
                    accent_hex=accent_hex,
                    bg_hex=bg_hex,
                    bg_image_path=bg_prev,
                    preview_width=250,
                )
                st.image(canvas_img, caption="Safe-Zone Placement Over Uploaded Frame")
            else:
                st.caption("No captions yet — add a row or run Auto-Transcribe above.")

        if st.button("✅ Save Approved Edit Plan", type="primary", width="stretch"):
            updated_plan = {
                "project_title": e_project_title.strip(),
                "event_date_location": e_event_meta.strip(),
                "hook_headline": e_hook_head.strip(),
                "hook_subline": e_hook_sub.strip(),
                "outro_headline": e_outro_head.strip(),
                "outro_subline": e_outro_sub.strip(),
                "credits_line": e_credits.strip(),
                "master_audio_spine": {
                    "source_file": e_spine_src or None,
                    "trim_start": round(float(e_trim_start), 2),
                    "trim_end": round(float(e_trim_end), 2),
                    "speed_factor": round(float(e_speed), 3),
                    "music_file": music_path.name if music_path else None,
                    "music_duck_volume": float(st.session_state.get("aud_duck", spine.get("music_duck_volume", 0.12))),
                    "music_swell_volume": float(st.session_state.get("aud_swell", spine.get("music_swell_volume", 0.65))),
                    "lpf_hz": int(st.session_state.get("aud_lpf_hz", spine.get("lpf_hz", 1400))),
                },
                "timeline_segments": _df_to_segments(edited_seg_df),
                "captions": _df_to_captions(edited_cap_df),
                "references_used": list(plan.get("references_used") or st.session_state["blueprint"].get("references_used") or []),
            }
            durations_map = {
                name: float(probe_asset(p, compute_blur=False).get("duration") or 0.0)
                for name, p in media_map.items()
                if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}
            }
            validated = validate_edit_plan(
                updated_plan,
                media_durations=durations_map,
                video_names=[p.name for p in video_paths],
                photo_names=[p.name for p in photo_paths],
                music_name=music_path.name if music_path else None,
                voice_name=voice_path.name if voice_path else None,
                logo_name=logo_path.name if logo_path else None,
                fallback_plan=plan,
            )
            st.session_state["edit_plan"] = validated
            st.success("Approved Edit Plan saved! Proceed to **4 · Audio & Render**.")

        with st.expander("Raw JSON Override (Advanced)"):
            raw_override = st.text_area("Edit Plan JSON", value=plan_to_json(plan), height=280, key="raw_json_box")
            if st.button("Apply Raw JSON"):
                try:
                    parsed = json.loads(raw_override)
                    st.session_state["edit_plan"] = parsed
                    st.success("Applied raw JSON Edit Plan.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Invalid JSON: {exc}")


# ===========================================================================
# TAB 4: Audio & Render
# ===========================================================================
with tab4:
    st.subheader("Audio Engineering & Multi-Track FFmpeg Render")
    plan = st.session_state.get("edit_plan")
    bp = st.session_state["blueprint"]
    pal = bp.get("palette", {})

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        res_label = st.selectbox("Resolution", options=list(RESOLUTION_PRESETS.keys()), index=1, key="opt_res_label")
    with r2:
        fps = st.selectbox("Frame Rate (CFR)", options=[24, 30, 60], index=1, key="opt_fps")
    with r3:
        aspect_label = st.selectbox("Aspect Mode", options=["Blurred Ambient Backdrop", "Center Crop"], index=0, key="opt_aspect")
    with r4:
        trans_label = st.selectbox("Transitions", options=["Hard Cut", "Crossfade", "Dip to Black"], index=1, key="opt_transition")

    a1, a2, a3 = st.columns(3, gap="large")
    with a1:
        duck_level = st.slider("Music Duck Level (under speech)", 0.05, 0.40, 0.12, 0.01, key="aud_duck")
        swell_level = st.slider("Music Swell Level (Act 1 / Act 3)", 0.30, 0.95, 0.65, 0.05, key="aud_swell")
    with a2:
        apply_lpf = st.checkbox("Apply low-pass filter on music during speech", value=True, key="aud_lpf_on")
        lpf_hz = st.slider("LPF Cutoff (Hz)", 600, 4000, 1400, 100, disabled=not apply_lpf, key="aud_lpf_hz")
    with a3:
        target_lufs = st.slider("Master Target Loudness (LUFS)", -16.0, -12.0, -14.0, 0.5, key="aud_lufs")
        crf = st.slider("H.264 CRF Quality", 18, 28, 22, 1, key="vid_crf")

    w1, w2 = st.columns(2)
    with w1:
        enable_watermark = st.checkbox("Overlay Logo / Watermark", value=(logo_path is not None), disabled=(logo_path is None), key="opt_wm")
    with w2:
        watermark_pos = st.selectbox("Watermark Position", ["top_right", "top_left", "bottom_right"], disabled=not enable_watermark, key="opt_wm_pos")

    target_res = RESOLUTION_PRESETS[res_label]
    aspect_mode = "blur" if aspect_label.startswith("Blurred") else "crop"
    transition_mode = {"Hard Cut": "hard", "Crossfade": "crossfade", "Dip to Black": "dip_black"}[trans_label]

    st.divider()
    if not plan:
        st.warning("No approved Edit Plan yet. Go to **2 · AI Director Plan** first, then review in **3 · Review & Fine-Tune**.")
    else:
        spine = plan.get("master_audio_spine") or {}
        segs = plan.get("timeline_segments") or []
        broll_cnt = sum(1 for s in segs if s.get("type") in {"broll_muted", "broll"})
        st.markdown("#### Pre-Render Routing Summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Audio Spine", spine.get("source_file") or "None")
        m2.metric("Spine Trim", f"{float(spine.get('trim_start') or 0):.1f}s–{float(spine.get('trim_end') or 0):.1f}s")
        m3.metric("Muted B-Roll Cuts", f"{broll_cnt}")
        m4.metric("Music Track", music_path.name if music_path else "Voice Only")

        if music_path:
            st.success(f"Music routing locked: `{music_path.name}` → LPF `{lpf_hz} Hz` (if enabled), duck `{duck_level:.2f}` under speech, swell `{swell_level:.2f}` intro/outro, mastered to `{target_lufs:.1f} LUFS`.")
        else:
            st.info("No background music uploaded — cleanly mastering continuous voice spine alone.")

        if st.button("🚀 Render Approved Edit Plan to MP4", type="primary", width="stretch"):
            progress_bar = st.progress(0.0, text="Starting multi-track render…")
            status_box = st.status("Executing approved JSON Edit Plan…", expanded=True)

            def _on_progress(frac: float, msg: str) -> None:
                progress_bar.progress(min(1.0, max(0.0, frac)), text=msg)
                status_box.write(msg)

            # Guarantee uploaded music stays bound inside the plan if user uploaded it after planning
            render_plan = json.loads(json.dumps(plan))
            render_plan.setdefault("master_audio_spine", {})
            if music_path:
                render_plan["master_audio_spine"]["music_file"] = music_path.name
            render_plan["master_audio_spine"]["music_duck_volume"] = float(duck_level)
            render_plan["master_audio_spine"]["music_swell_volume"] = float(swell_level)
            render_plan["master_audio_spine"]["lpf_hz"] = int(lpf_hz)

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_mp4 = OUT_DIR / f"autoreel_v2_{stamp}.mp4"
            plan_json_path = OUT_DIR / f"autoreel_v2_{stamp}_edit_plan.json"
            plan_json_path.write_text(plan_to_json(render_plan), encoding="utf-8")

            cfg = RenderConfig(
                resolution=target_res,
                fps=int(fps),
                crf=int(crf),
                preset="veryfast",
                aspect_mode=aspect_mode,
                transition=transition_mode,
                downscale_high_res=bool(downscale_high_res),
                enable_watermark=bool(enable_watermark),
                watermark_position=watermark_pos,
                bg_hex=pal.get("background_hex", DEFAULT_BG_HEX),
                primary_accent_hex=pal.get("primary_accent_hex", DEFAULT_PRIMARY_ACCENT),
                secondary_accent_hex=pal.get("secondary_accent_hex", "#38BDF8"),
                duck_level=float(duck_level),
                swell_level=float(swell_level),
                apply_lpf=bool(apply_lpf),
                lpf_hz=int(lpf_hz),
                target_lufs=float(target_lufs),
                beat_times=list(bp.get("beat_times") or []),
            )

            try:
                render_info = compose_from_edit_plan(
                    edit_plan=render_plan,
                    media_map=media_map,
                    output_mp4=output_mp4,
                    config=cfg,
                    logo_path=logo_path,
                    progress_cb=_on_progress,
                )
                status_box.write("Running automated post-render QA scorecard…")
                qa = run_qa_report(
                    output_mp4,
                    expected_resolution=target_res,
                    expected_fps=int(fps),
                    expected_duration=float(render_info["target_duration"]),
                    target_lufs=float(target_lufs),
                )
                st.session_state["last_render"] = render_info
                st.session_state["last_qa"] = qa
                st.session_state["last_plan_path"] = str(plan_json_path)
                st.session_state["edit_plan"] = render_plan
                status_box.update(label=f"Render complete — QA Status: {qa['overall_status']}", state="complete", expanded=False)
                st.success("Render complete! Open **5 · QA & Export** to preview and download.")
            except Exception as exc:
                status_box.update(label="Render failed", state="error", expanded=True)
                st.error(f"Render error: {exc}")


# ===========================================================================
# TAB 5: QA & Export
# ===========================================================================
with tab5:
    last_render = st.session_state.get("last_render")
    last_qa = st.session_state.get("last_qa")
    last_plan_path = st.session_state.get("last_plan_path")

    if not last_render or not last_qa or not Path(last_render["output_path"]).is_file():
        st.info("No rendered reel yet. Approve your Edit Plan and click **Render Approved Edit Plan to MP4** in Tab 4.")
    else:
        mp4_path = Path(last_render["output_path"])
        metrics = last_qa["metrics"]
        v_col, q_col = st.columns([0.9, 1.3], gap="large")

        with v_col:
            st.subheader("Final Preview")
            st.video(str(mp4_path))
            st.download_button(
                "⬇ Download Final MP4",
                data=mp4_path.read_bytes(),
                file_name=mp4_path.name,
                mime="video/mp4",
                type="primary",
                width="stretch",
            )
            plan_txt = (
                Path(last_plan_path).read_text(encoding="utf-8")
                if (last_plan_path and Path(last_plan_path).is_file())
                else plan_to_json(st.session_state.get("edit_plan") or {})
            )
            st.download_button(
                "⬇ Download Final JSON Edit Plan",
                data=plan_txt,
                file_name=f"{mp4_path.stem}_edit_plan.json",
                mime="application/json",
                width="stretch",
            )

        with q_col:
            st.subheader("Automated QA Scorecard")
            overall = last_qa["overall_status"]
            if overall == "PASS":
                st.success("Overall QA Status: **PASS** — Ready to publish.")
            elif overall == "WARN":
                st.warning("Overall QA Status: **WARN** — Review flagged rows below.")
            else:
                st.error("Overall QA Status: **FAIL** — Resolve failed checks before posting.")

            km1, km2, km3, km4 = st.columns(4)
            lufs_val = metrics.get("integrated_lufs")
            tp_val = metrics.get("true_peak_db")
            km1.metric("Integrated LUFS", f"{lufs_val:.1f}" if lufs_val is not None else "n/a")
            km2.metric("True Peak dBFS", f"{tp_val:.2f}" if tp_val is not None else "n/a")
            km3.metric("Resolution / FPS", f"{metrics['resolution']} @ {metrics['fps']:.0f}")
            km4.metric("Size / Duration", f"{metrics['file_size_mb']:.2f} MB / {metrics['duration_sec']:.1f}s")

            qa_df = pd.DataFrame(last_qa["rows"]).rename(columns={
                "check": "Check",
                "metric": "Measured",
                "target": "Target",
                "status": "Status",
                "details": "Details",
            })
            st.dataframe(qa_df.style.map(_style_qa_status, subset=["Status"]), hide_index=True, width="stretch")

            with st.expander("Audio Routing & Render Metadata"):
                st.json({"render": last_render, "raw_qa_events": last_qa["raw_events"]})

    st.divider()
    if st.button("🧹 Clean Temp & Session Render Artifacts"):
        rt_cnt = cleanup_directory_contents(session_dir)
        ro_cnt = cleanup_directory_contents(OUT_DIR)
        st.session_state["upload_cache"] = {}
        st.session_state["inspection"] = None
        st.session_state["last_render"] = None
        st.session_state["last_qa"] = None
        st.success(f"Cleaned {rt_cnt} temp item(s) and {ro_cnt} output item(s).")
