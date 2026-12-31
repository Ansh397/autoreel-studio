"""AutoReel Studio — Lightweight Streamlit & FFmpeg Social Reel Generator."""

from __future__ import annotations

import hashlib
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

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
from core.composer import RenderConfig, compose_reel
from core.probe import probe_asset
from core.qa_report import run_qa_report
from core.reference_analyzer import (
    analyze_reference,
    blueprint_to_json,
    default_style_blueprint,
)

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AutoReel Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ensure_runtime_dirs()

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    .ar-hero {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 65%, #1E293B 100%);
        border: 1px solid rgba(245, 183, 49, 0.30);
        border-radius: 14px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
    }
    .ar-hero h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #F8FAFC;
    }
    .ar-hero p {
        margin: 0.25rem 0 0 0;
        font-size: 0.92rem;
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
        font-size: 0.78rem;
        margin: 0.12rem 0.25rem 0.12rem 0;
    }
    .ar-badge-info {
        display: inline-block;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.45);
        color: #7DD3FC;
        border-radius: 6px;
        padding: 0.18rem 0.5rem;
        font-size: 0.78rem;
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


# ---------------------------------------------------------------------------
# Cached Resources (loaded strictly on demand)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _get_cached_whisper(model_size: str) -> Any:
    return load_whisper_model(model_size=model_size)


@st.cache_data(ttl=300, show_spinner=False)
def _check_runtime_status() -> dict[str, Any]:
    try:
        ffmpeg_ok = bool(get_ffmpeg_path())
    except RuntimeError:
        ffmpeg_ok = False
    try:
        ffprobe_ok = bool(get_ffprobe_path())
    except RuntimeError:
        ffprobe_ok = False
    fonts = discover_fonts()
    return {
        "ffmpeg": ffmpeg_ok,
        "ffprobe": ffprobe_ok,
        "whisper": has_faster_whisper(),
        "sans_font": fonts["sans_regular"].name if fonts["sans_regular"] else "fallback",
        "serif_font": fonts["serif_italic"].name if fonts["serif_italic"] else "fallback",
    }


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
    st.session_state.setdefault(
        "captions_df",
        pd.DataFrame(
            [
                {
                    "Start (s)": 2.2,
                    "End (s)": 5.2,
                    "Caption Text": "Welcome to AutoReel Studio",
                    "Highlight Word": "AutoReel",
                }
            ],
            columns=CAPTION_COLUMNS,
        ),
    )
    st.session_state.setdefault("last_render", None)
    st.session_state.setdefault("last_qa", None)
    st.session_state.setdefault("last_blueprint_path", None)


def _safe_filename(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
    return stem or f"asset_{int(time.time())}"


def _persist_uploaded_file(uploaded_file: Any, subfolder: str) -> Path:
    """Save a Streamlit UploadedFile once per session (keyed by name + size + hash)."""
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


def _render_asset_table(label: str, metas: list[dict[str, Any]]) -> None:
    if not metas:
        return
    rows = []
    for m in metas:
        res_str = f"{m['display_width']}×{m['display_height']}" if m["media_type"] != "audio" else "—"
        rows.append({
            "File": m["filename"],
            "Type": m["media_type"],
            "Resolution": res_str,
            "Rotation": f"{m['rotation']}°" if m["rotation"] else "0°",
            "FPS": f"{m['fps']:.2f}" if m["fps"] else "—",
            "Duration": f"{m['duration']:.2f}s" if m["media_type"] != "image" else "still",
            "Audio": "Yes" if m["has_audio"] else "No",
            "Blur": f"{m['blur_score']:.0f} ({m['blur_flag']})" if m["blur_score"] is not None else "n/a",
            "Size": f"{m['file_size_mb']:.2f} MB",
        })
    st.caption(f"**{label}** ({len(metas)})")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    for m in metas:
        if m["warnings"]:
            badges = []
            for w in m["warnings"]:
                cls = "ar-badge-warn" if w["level"] == "warn" else "ar-badge-info"
                badges.append(f'<span class="{cls}"><b>{m["filename"]}</b>: {w["message"]}</span>')
            st.markdown("".join(badges), unsafe_allow_html=True)


def _style_qa_status(val: str) -> str:
    if val == "PASS":
        return "color: #4ADE80; font-weight: 700;"
    if val == "WARN":
        return "color: #FCD34D; font-weight: 700;"
    return "color: #F87171; font-weight: 700;"


# ---------------------------------------------------------------------------
# App Header
# ---------------------------------------------------------------------------
_init_session()
rt = _check_runtime_status()

st.markdown(
    f"""
    <div class="ar-hero">
        <div>
            <h1>🎬 AutoReel Studio</h1>
            <p>Lightweight FFmpeg + Pillow reel assembler · CFR H.264/AAC · EBU R128 loudness · Hinglish-safe captions</p>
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
    st.error(
        "FFmpeg / FFprobe binaries were not detected. Ensure `ffmpeg` is installed "
        "(included automatically via `packages.txt` on Streamlit Community Cloud)."
    )
    st.stop()

# ---------------------------------------------------------------------------
# 4-Tab Studio Workflow
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "1 · Media & Reference",
    "2 · Edit & Captions",
    "3 · Audio & Render",
    "4 · QA & Export",
])

# ===========================================================================
# TAB 1: Media & Reference
# ===========================================================================
with tab1:
    col_l, col_r = st.columns([1.2, 1.0], gap="large")

    with col_l:
        st.subheader("Upload Assets")
        aroll_uploads = st.file_uploader(
            "A-Roll Videos (main speech / testimonial / hero footage)",
            type=["mp4", "mov", "mkv", "m4v", "webm"],
            accept_multiple_files=True,
            key="u_aroll",
        )
        broll_uploads = st.file_uploader(
            "B-Roll Videos (optional cutaways)",
            type=["mp4", "mov", "mkv", "m4v", "webm"],
            accept_multiple_files=True,
            key="u_broll",
        )
        photo_uploads = st.file_uploader(
            "Photos (Act 1 beat-synced collage or photo-only reel)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
            key="u_photos",
        )
        sub_c1, sub_c2 = st.columns(2)
        with sub_c1:
            music_upload = st.file_uploader(
                "Background Audio / Music",
                type=["mp3", "wav", "m4a", "aac", "ogg", "flac"],
                key="u_music",
            )
            voice_upload = st.file_uploader(
                "Dedicated Voiceover (optional)",
                type=["mp3", "wav", "m4a", "aac", "ogg", "flac"],
                key="u_voice",
            )
        with sub_c2:
            ref_upload = st.file_uploader(
                "Reference Reel (optional style & BPM source)",
                type=["mp4", "mov", "mkv", "m4v", "webm"],
                key="u_ref",
            )
            logo_upload = st.file_uploader(
                "Brand Logo / Watermark (optional PNG)",
                type=["png", "jpg", "jpeg", "webp"],
                key="u_logo",
            )

        downscale_high_res = st.checkbox(
            "Auto-downscale clips above 1080p before compositing (recommended for Cloud RAM)",
            value=True,
            key="opt_downscale",
        )

    aroll_paths = _persist_uploaded_list(aroll_uploads, "aroll")
    broll_paths = _persist_uploaded_list(broll_uploads, "broll")
    photo_paths = _persist_uploaded_list(photo_uploads, "photos")
    music_path = _persist_uploaded_file(music_upload, "music") if music_upload else None
    voice_path = _persist_uploaded_file(voice_upload, "voice") if voice_upload else None
    ref_path = _persist_uploaded_file(ref_upload, "ref") if ref_upload else None
    logo_path = _persist_uploaded_file(logo_upload, "logo") if logo_upload else None

    # Target resolution hint for mismatch warnings (kept synced with Tab 2 widget key)
    current_res_label = st.session_state.get("opt_res_label", list(RESOLUTION_PRESETS.keys())[1])
    current_res = RESOLUTION_PRESETS.get(current_res_label, (1080, 1920))

    with col_r:
        st.subheader("Reference Style Blueprint")
        st.caption(
            "Dissects BPM/beat timestamps (librosa), dominant palette (Pillow), "
            "and scene-cut cadence (FFmpeg). Falls back cleanly to 92 BPM & marigold gold `#F5B731`."
        )
        analyze_src = ref_path or music_path
        bcol1, bcol2 = st.columns(2)
        with bcol1:
            analyze_clicked = st.button(
                "🔍 Analyze Reference / Audio",
                disabled=(analyze_src is None),
                width="stretch",
                type="primary",
            )
        with bcol2:
            if st.button("↺ Reset Default Style", width="stretch"):
                st.session_state["blueprint"] = default_style_blueprint(resolution=current_res)
                st.toast("Reset to default 92 BPM + #F5B731 marigold gold style.")

        if analyze_clicked and analyze_src is not None:
            with st.spinner(f"Analyzing {analyze_src.name}…"):
                st.session_state["blueprint"] = analyze_reference(
                    analyze_src,
                    target_duration=float(st.session_state.get("opt_duration", 15)),
                    resolution=current_res,
                )
            st.success(f"Extracted blueprint from **{analyze_src.name}**")

        bp = st.session_state["blueprint"]
        pal = bp.get("palette", {})
        m1, m2, m3 = st.columns(3)
        m1.metric("BPM", f"{bp.get('bpm', 92.0):.1f}")
        m2.metric("Beat Hits", f"{len(bp.get('beat_times', []))}")
        m3.metric("Avg Shot", f"{bp.get('avg_shot_duration_sec', 2.5):.2f}s")

        if bp.get("used_fallback"):
            st.info("Using default fallback style (92 BPM, `#F5B731` marigold gold).")
        for note in bp.get("notes") or []:
            st.caption(f"• {note}")

        swatches_html = "".join([
            f'<span class="ar-swatch"><span class="ar-swatch-dot" style="background:{pal.get("background_hex", DEFAULT_BG_HEX)};"></span>BG {pal.get("background_hex", DEFAULT_BG_HEX)}</span>',
            f'<span class="ar-swatch"><span class="ar-swatch-dot" style="background:{pal.get("primary_accent_hex", DEFAULT_PRIMARY_ACCENT)};"></span>Primary {pal.get("primary_accent_hex", DEFAULT_PRIMARY_ACCENT)}</span>',
            f'<span class="ar-swatch"><span class="ar-swatch-dot" style="background:{pal.get("secondary_accent_hex", "#38BDF8")};"></span>Secondary {pal.get("secondary_accent_hex", "#38BDF8")}</span>',
        ])
        st.markdown(swatches_html, unsafe_allow_html=True)

        st.download_button(
            "⬇ Download Style Blueprint JSON",
            data=blueprint_to_json(bp),
            file_name="autoreel_style_blueprint.json",
            mime="application/json",
            width="stretch",
        )
        with st.expander("Inspect Raw Blueprint JSON"):
            st.json(bp)

    st.divider()
    st.subheader("Asset Probe & Health Triage")
    any_assets = any([aroll_paths, broll_paths, photo_paths, music_path, voice_path, ref_path])
    if not any_assets:
        st.caption("Upload one or more videos, photos, or audio tracks above to run `ffprobe` inspection and blur triage.")
    else:
        if aroll_paths:
            _render_asset_table("A-Roll Videos", [probe_asset(p, target_resolution=current_res) for p in aroll_paths])
        if broll_paths:
            _render_asset_table("B-Roll Videos", [probe_asset(p, target_resolution=current_res) for p in broll_paths])
        if photo_paths:
            _render_asset_table("Photos", [probe_asset(p, target_resolution=current_res) for p in photo_paths])
        audio_metas = [
            probe_asset(p, target_resolution=current_res, compute_blur=False)
            for p in [music_path, voice_path] if p is not None
        ]
        if audio_metas:
            _render_asset_table("Audio Tracks", audio_metas)
        if ref_path is not None:
            _render_asset_table("Reference Reel", [probe_asset(ref_path, target_resolution=current_res)])


# ===========================================================================
# TAB 2: Edit & Captions
# ===========================================================================
with tab2:
    bp = st.session_state["blueprint"]
    accent_hex = bp.get("palette", {}).get("primary_accent_hex", DEFAULT_PRIMARY_ACCENT)
    bg_hex = bp.get("palette", {}).get("background_hex", DEFAULT_BG_HEX)
    sec_hex = bp.get("palette", {}).get("secondary_accent_hex", "#38BDF8")

    st.subheader("Timeline & Canvas Settings")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        res_label = st.selectbox(
            "Resolution",
            options=list(RESOLUTION_PRESETS.keys()),
            index=1,
            key="opt_res_label",
        )
    with c2:
        fps = st.selectbox("Frame Rate (CFR)", options=[24, 30, 60], index=1, key="opt_fps")
    with c3:
        target_duration = st.slider("Target Duration (s)", min_value=5, max_value=90, value=15, step=1, key="opt_duration")
    with c4:
        aspect_label = st.selectbox(
            "Aspect Mode",
            options=["Blurred Ambient Backdrop", "Center Crop"],
            index=0,
            key="opt_aspect",
        )

    t1, t2, t3 = st.columns(3)
    with t1:
        trans_label = st.selectbox(
            "Transitions",
            options=["Hard Cut", "Crossfade", "Dip to Black"],
            index=1,
            key="opt_transition",
        )
    with t2:
        badge_text = st.text_input("Top Context Badge (optional)", value="", placeholder="e.g. Camp Highlights · Day 1", key="opt_badge")
    with t3:
        enable_watermark = st.checkbox(
            "Show Logo / Watermark",
            value=(logo_path is not None),
            disabled=(logo_path is None),
            key="opt_watermark",
        )
        watermark_pos = st.selectbox(
            "Watermark Position",
            options=["top_right", "top_left", "bottom_right"],
            index=0,
            disabled=not enable_watermark,
            key="opt_wm_pos",
        )

    target_res = RESOLUTION_PRESETS[res_label]
    aspect_mode = "blur" if aspect_label.startswith("Blurred") else "crop"
    transition_map = {"Hard Cut": "hard", "Crossfade": "crossfade", "Dip to Black": "dip_black"}
    transition_mode = transition_map[trans_label]

    st.divider()
    act_l, act_r = st.columns(2, gap="large")
    with act_l:
        st.markdown("#### Act 1 · Hook Card")
        enable_hook = st.checkbox("Include Hook Title Card", value=True, key="opt_hook_on")
        hook_dur = st.slider("Hook Card Duration (s)", 1.0, 3.5, 2.0, 0.25, disabled=not enable_hook, key="opt_hook_dur")
        hook_eyebrow = st.text_input("Hook Eyebrow", value="HIGHLIGHT REEL", disabled=not enable_hook, key="opt_hook_eye")
        hook_headline = st.text_input("Hook Headline (Serif Italic)", value="Unforgettable Moments", disabled=not enable_hook, key="opt_hook_head")
        hook_subtitle = st.text_input("Hook Subtitle", value="Captured in motion", disabled=not enable_hook, key="opt_hook_sub")
        hook_collage_dur = st.slider("Act 1 Photo Collage Duration (s)", 1.5, 5.0, 3.0, 0.25, key="opt_collage_dur")

    with act_r:
        st.markdown("#### Act 3 · Branded Outro Card")
        enable_outro = st.checkbox("Include Outro Card", value=True, key="opt_outro_on")
        outro_dur = st.slider("Outro Duration (s)", 1.2, 4.0, 2.5, 0.25, disabled=not enable_outro, key="opt_outro_dur")
        outro_eyebrow = st.text_input("Outro Eyebrow", value="THANK YOU", disabled=not enable_outro, key="opt_outro_eye")
        outro_headline = st.text_input("Outro Headline (Serif Italic)", value="See You Next Time", disabled=not enable_outro, key="opt_outro_head")
        outro_subtitle = st.text_input("Outro Subtitle", value="Follow for more updates", disabled=not enable_outro, key="opt_outro_sub")
        outro_sponsor = st.text_input("Sponsor / CTA Line (optional)", value="", placeholder="Presented by Your Brand", disabled=not enable_outro, key="opt_outro_spon")

    st.divider()
    st.subheader("Hinglish-Safe Captions & Safe-Zone Preview")
    st.caption(
        "Review and edit every cue manually below to avoid garbled Devanagari/Hinglish transcripts on noisy event audio. "
        "Whisper loads strictly on demand (CPU int8) only when you click **Auto-Transcribe Audio**."
    )

    tr_c1, tr_c2, tr_c3, tr_c4 = st.columns([1.6, 0.8, 0.8, 1.2])
    source_options: dict[str, Path] = {}
    if voice_path is not None:
        source_options[f"Voiceover: {voice_path.name}"] = voice_path
    for p in aroll_paths:
        source_options[f"A-Roll: {p.name}"] = p
    if music_path is not None:
        source_options[f"Background Audio: {music_path.name}"] = music_path

    with tr_c1:
        transcribe_choice = st.selectbox(
            "Transcription Source",
            options=list(source_options.keys()) if source_options else ["Upload audio or A-Roll first"],
            disabled=not source_options,
        )
    with tr_c2:
        whisper_size = st.selectbox("Model", options=["tiny", "base"], index=0, disabled=not rt["whisper"])
    with tr_c3:
        whisper_lang = st.selectbox("Language", options=["auto", "en", "hi"], index=0, disabled=not rt["whisper"])
    with tr_c4:
        st.write("")
        st.write("")
        transcribe_clicked = st.button(
            "🎙 Auto-Transcribe Audio",
            disabled=(not rt["whisper"] or not source_options),
            width="stretch",
        )

    if not rt["whisper"]:
        st.warning("Optional `faster-whisper` is not installed; edit captions manually below.")

    if transcribe_clicked and source_options:
        src_media = source_options[transcribe_choice]
        with st.spinner(f"Loading faster-whisper ({whisper_size}, CPU int8) and transcribing {src_media.name}…"):
            try:
                model = _get_cached_whisper(whisper_size)
                cues = transcribe_audio_to_cues(
                    src_media,
                    model=model,
                    language=None if whisper_lang == "auto" else whisper_lang,
                    max_duration=float(target_duration),
                )
                if cues:
                    st.session_state["captions_df"] = pd.DataFrame(cues, columns=CAPTION_COLUMNS)
                    st.success(f"Generated {len(cues)} cue(s). Please verify Hinglish spelling below.")
                else:
                    st.warning("No speech segments detected in that source.")
            except Exception as exc:
                st.error(f"Transcription failed: {exc}")

    ed_col, prev_col = st.columns([1.45, 0.75], gap="large")
    with ed_col:
        edited_df = st.data_editor(
            st.session_state["captions_df"],
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            column_config={
                "Start (s)": st.column_config.NumberColumn("Start (s)", min_value=0.0, max_value=120.0, step=0.1, format="%.2f"),
                "End (s)": st.column_config.NumberColumn("End (s)", min_value=0.2, max_value=120.0, step=0.1, format="%.2f"),
                "Caption Text": st.column_config.TextColumn("Caption Text (max 2 lines rec.)", width="large"),
                "Highlight Word": st.column_config.TextColumn("Highlight Word", width="medium"),
            },
            key="caption_editor",
        )
        st.session_state["captions_df"] = edited_df
        clean_captions = normalize_caption_rows(edited_df.to_dict("records"), max_duration=float(target_duration))
        zone = safe_zone_for_resolution(*target_res)
        st.caption(
            f"Active cues: **{len(clean_captions)}** · Safe zone on {target_res[0]}×{target_res[1]}: "
            f"`x = {zone['x_min']}–{zone['x_max']} px`, `y = {zone['y_min']}–{zone['y_max']} px`"
        )

    with prev_col:
        st.markdown("##### Live Pill & Safe-Zone Preview")
        if clean_captions:
            sample = clean_captions[0]
            preview_idx = 0
            if len(clean_captions) > 1:
                preview_idx = st.selectbox(
                    "Preview Cue",
                    options=list(range(len(clean_captions))),
                    format_func=lambda i: f"#{i + 1}: {clean_captions[i]['Start (s)']:.1f}s – {clean_captions[i]['Caption Text'][:26]}",
                )
                sample = clean_captions[preview_idx]
            pill_img, _ = render_caption_pill(
                sample["Caption Text"],
                highlight_word=sample["Highlight Word"],
                resolution=target_res,
                accent_hex=accent_hex,
            )
            st.image(pill_img, caption="RGBA Subtitle Pill PNG")
            frame_preview = render_caption_preview_canvas(
                sample["Caption Text"],
                highlight_word=sample["Highlight Word"],
                resolution=target_res,
                accent_hex=accent_hex,
                bg_hex=bg_hex,
                preview_width=260,
            )
            st.image(frame_preview, caption="Locked Safe-Zone Position")
        else:
            st.caption("Add a caption row to preview Pillow pill rendering.")


# ===========================================================================
# TAB 3: Audio & Render
# ===========================================================================
with tab3:
    st.subheader("Audio Engineering & Mastering")
    ac1, ac2, ac3 = st.columns(3, gap="large")
    with ac1:
        duck_level = st.slider(
            "Music Duck Level (under speech)",
            min_value=0.05,
            max_value=0.40,
            value=0.12,
            step=0.01,
            help="Music sits at this level under voice and swells to 0.65 during intro/outro.",
            key="aud_duck",
        )
        apply_lpf = st.checkbox("Warm low-pass filter on music during speech", value=True, key="aud_lpf_on")
        lpf_hz = st.slider(
            "LPF Cutoff (Hz)",
            min_value=600,
            max_value=4000,
            value=1400,
            step=100,
            disabled=not apply_lpf,
            key="aud_lpf_hz",
        )
    with ac2:
        voice_speed = st.slider(
            "Voice Speed Factor (pitch-preserving atempo)",
            min_value=0.90,
            max_value=1.30,
            value=1.00,
            step=0.02,
            key="aud_speed",
        )
        target_lufs = st.slider(
            "Master Target Loudness (LUFS)",
            min_value=-16.0,
            max_value=-12.0,
            value=-14.0,
            step=0.5,
            help="Instagram Reels / YouTube Shorts standard is -14 LUFS, TP ≤ -1.2 dBTP.",
            key="aud_lufs",
        )
    with ac3:
        crf = st.slider(
            "H.264 CRF Quality (lower = sharper, larger)",
            min_value=18,
            max_value=28,
            value=22,
            step=1,
            key="vid_crf",
        )
        st.caption("Encoder preset: `veryfast` · `yuv420p` · CFR · AAC 48 kHz stereo `192k` · `+faststart`")

    st.divider()
    st.subheader("Pre-Render Summary")
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Visual Assets", f"{len(aroll_paths)}A / {len(broll_paths)}B / {len(photo_paths)}P")
    s2.metric("Canvas", f"{target_res[0]}×{target_res[1]}")
    s3.metric("FPS / CRF", f"{fps} / {crf}")
    s4.metric("Duration", f"{target_duration}s")
    s5.metric("Captions", f"{len(clean_captions)}")

    has_render_inputs = bool(aroll_paths or broll_paths or photo_paths or enable_hook or enable_outro)
    if not (aroll_paths or broll_paths or photo_paths):
        st.info("Tip: Upload A-Roll, B-Roll, or Photos in Tab 1 for a full reel (title-card-only preview is also supported).")

    render_clicked = st.button(
        "🚀 Render Reel MP4",
        type="primary",
        disabled=not has_render_inputs,
        width="stretch",
    )

    if render_clicked:
        progress_bar = st.progress(0.0, text="Starting render…")
        status_box = st.status("Assembling reel with FFmpeg & Pillow…", expanded=True)

        def _on_progress(frac: float, msg: str) -> None:
            progress_bar.progress(min(1.0, max(0.0, frac)), text=msg)
            status_box.write(msg)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_mp4 = OUT_DIR / f"autoreel_{stamp}.mp4"
        bp_json_path = OUT_DIR / f"autoreel_{stamp}_blueprint.json"
        bp_json_path.write_text(blueprint_to_json(bp), encoding="utf-8")

        cfg = RenderConfig(
            resolution=target_res,
            fps=int(fps),
            target_duration=float(target_duration),
            crf=int(crf),
            preset="veryfast",
            aspect_mode=aspect_mode,
            transition=transition_mode,
            downscale_high_res=bool(downscale_high_res),
            enable_hook_card=bool(enable_hook),
            hook_duration=float(hook_dur),
            hook_eyebrow=hook_eyebrow,
            hook_headline=hook_headline,
            hook_subtitle=hook_subtitle,
            hook_collage_duration=float(hook_collage_dur),
            enable_outro_card=bool(enable_outro),
            outro_duration=float(outro_dur),
            outro_eyebrow=outro_eyebrow,
            outro_headline=outro_headline,
            outro_subtitle=outro_subtitle,
            outro_sponsor=outro_sponsor,
            badge_text=badge_text,
            enable_watermark=bool(enable_watermark),
            watermark_position=watermark_pos,
            bg_hex=bg_hex,
            primary_accent_hex=accent_hex,
            secondary_accent_hex=sec_hex,
            duck_level=float(duck_level),
            apply_lpf=bool(apply_lpf),
            lpf_hz=int(lpf_hz),
            voice_speed=float(voice_speed),
            target_lufs=float(target_lufs),
            beat_times=list(bp.get("beat_times") or []),
        )

        try:
            render_info = compose_reel(
                output_mp4=output_mp4,
                config=cfg,
                aroll_videos=aroll_paths,
                broll_videos=broll_paths,
                photos=photo_paths,
                music_path=music_path,
                voice_path=voice_path,
                logo_path=logo_path,
                caption_rows=clean_captions,
                progress_cb=_on_progress,
            )
            status_box.write("Running automated post-render QA scorecard…")
            qa = run_qa_report(
                output_mp4,
                expected_resolution=target_res,
                expected_fps=int(fps),
                expected_duration=float(target_duration),
                target_lufs=float(target_lufs),
            )
            st.session_state["last_render"] = render_info
            st.session_state["last_qa"] = qa
            st.session_state["last_blueprint_path"] = str(bp_json_path)
            status_box.update(label=f"Render finished — QA Status: {qa['overall_status']}", state="complete", expanded=False)
            st.success("Reel rendered and verified! Open **Tab 4 · QA & Export** to preview and download.")
        except Exception as exc:
            status_box.update(label="Render failed", state="error", expanded=True)
            st.error(f"Render error: {exc}")


# ===========================================================================
# TAB 4: QA & Export
# ===========================================================================
with tab4:
    last_render = st.session_state.get("last_render")
    last_qa = st.session_state.get("last_qa")
    last_bp_path = st.session_state.get("last_blueprint_path")

    if not last_render or not last_qa or not Path(last_render["output_path"]).is_file():
        st.info("No rendered reel yet. Configure assets and click **Render Reel MP4** in Tab 3.")
    else:
        mp4_path = Path(last_render["output_path"])
        metrics = last_qa["metrics"]

        v_col, q_col = st.columns([0.9, 1.3], gap="large")
        with v_col:
            st.subheader("Final Preview")
            st.video(str(mp4_path))

            mp4_bytes = mp4_path.read_bytes()
            st.download_button(
                "⬇ Download Final MP4",
                data=mp4_bytes,
                file_name=mp4_path.name,
                mime="video/mp4",
                type="primary",
                width="stretch",
            )
            bp_data = (
                Path(last_bp_path).read_text(encoding="utf-8")
                if (last_bp_path and Path(last_bp_path).is_file())
                else blueprint_to_json(st.session_state["blueprint"])
            )
            st.download_button(
                "⬇ Download Style Blueprint JSON",
                data=bp_data,
                file_name=f"{mp4_path.stem}_blueprint.json",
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
            styled = qa_df.style.map(_style_qa_status, subset=["Status"])
            st.dataframe(styled, hide_index=True, width="stretch")

            with st.expander("FFmpeg & Render Metadata"):
                st.json({
                    "render": last_render,
                    "raw_qa_events": last_qa["raw_events"],
                })

    st.divider()
    if st.button("🧹 Clean Temp & Session Render Artifacts"):
        removed_temp = cleanup_directory_contents(Path(st.session_state["session_dir"]))
        removed_out = cleanup_directory_contents(OUT_DIR)
        st.session_state["upload_cache"] = {}
        st.session_state["last_render"] = None
        st.session_state["last_qa"] = None
        st.success(f"Cleaned {removed_temp} temp item(s) and {removed_out} output item(s).")
