"""Hinglish-safe subtitle helpers, lazy faster-whisper transcription, and Pillow RGBA renderers."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont

from core import (
    DEFAULT_BG_HEX,
    DEFAULT_PRIMARY_ACCENT,
    DEFAULT_SECONDARY_ACCENT,
    DEFAULT_TEXT_HEX,
    FONTS_DIR,
    clamp,
    hex_to_rgb,
    safe_zone_for_resolution,
)

CAPTION_COLUMNS = ["Start (s)", "End (s)", "Caption Text", "Highlight Word"]

try:
    from faster_whisper import WhisperModel  # type: ignore

    _HAS_WHISPER = True
except ImportError:
    WhisperModel = None
    _HAS_WHISPER = False


def has_faster_whisper() -> bool:
    """Return True if optional faster-whisper is installed."""
    return _HAS_WHISPER


def _find_font_file(candidates: Sequence[str], keywords: Sequence[str]) -> Path | None:
    if not FONTS_DIR.exists():
        return None
    for name in candidates:
        p = FONTS_DIR / name
        if p.is_file():
            return p
    all_ttfs = sorted(FONTS_DIR.glob("*.ttf"))
    for p in all_ttfs:
        lower = p.name.lower()
        if all(kw in lower for kw in keywords):
            return p
    return None


def discover_fonts() -> dict[str, Path | None]:
    """Locate sans-serif regular, sans-serif bold, and italic serif TTF fonts in assets/fonts/."""
    sans_regular = _find_font_file(
        ["Inter-Regular.ttf", "Roboto-Regular.ttf", "segoeui.ttf", "arial.ttf"],
        ["inter", "regular"],
    ) or _find_font_file([], ["sans"]) or _find_font_file([], ["roboto"]) or _find_font_file([], ["arial"])
    if sans_regular is None and FONTS_DIR.exists():
        non_italic = [p for p in sorted(FONTS_DIR.glob("*.ttf")) if "italic" not in p.name.lower() and "playfair" not in p.name.lower()]
        if non_italic:
            sans_regular = non_italic[0]

    sans_bold = _find_font_file(
        ["Inter-Bold.ttf", "Roboto-Bold.ttf", "segoeuib.ttf", "arialbd.ttf"],
        ["bold"],
    ) or sans_regular

    serif_italic = _find_font_file(
        ["PlayfairDisplay-Italic.ttf", "PlayfairDisplay-SemiBoldItalic.ttf", "georgiai.ttf", "timesi.ttf"],
        ["italic"],
    ) or sans_regular

    return {
        "sans_regular": sans_regular,
        "sans_bold": sans_bold,
        "serif_italic": serif_italic,
    }


def load_font(role: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a TTF font from assets/fonts/ by role with graceful fallback to ImageFont.load_default()."""
    fonts = discover_fonts()
    path = fonts.get(role) or fonts.get("sans_regular")
    if path and path.is_file():
        try:
            return ImageFont.truetype(str(path), max(10, int(size)))
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=max(10, int(size)))
    except TypeError:
        return ImageFont.load_default()


def load_whisper_model(model_size: str = "tiny") -> Any:
    """Instantiate CPU int8 faster-whisper model (caller wraps with @st.cache_resource)."""
    if not _HAS_WHISPER or WhisperModel is None:
        raise RuntimeError(
            "faster-whisper is not installed. Install it via `pip install faster-whisper` "
            "or enter captions manually in the editor."
        )
    safe_size = model_size if model_size in {"tiny", "base"} else "tiny"
    return WhisperModel(safe_size, device="cpu", compute_type="int8")


def _suggest_highlight_word(text: str) -> str:
    stopwords = {
        "the", "and", "for", "with", "that", "this", "from", "your", "have", "will",
        "into", "about", "what", "when", "they", "their", "been", "were", "are", "hai",
        "aur", "mein", "kar", "ke", "ka", "ki", "se", "ko", "bhi", "toh",
    }
    words = [re.sub(r"^[^\w]+|[^\w]+$", "", w) for w in text.split()]
    candidates = [w for w in words if len(w) >= 4 and w.lower() not in stopwords]
    if candidates:
        return max(candidates, key=len)
    return words[0] if words else ""


def transcribe_audio_to_cues(
    media_path: str | Path,
    *,
    model: Any = None,
    model_size: str = "tiny",
    language: str | None = None,
    max_duration: float | None = None,
) -> list[dict[str, Any]]:
    """Transcribe audio/video into editable caption cue rows (never auto-runs on startup)."""
    active_model = model if model is not None else load_whisper_model(model_size=model_size)
    segments, _ = active_model.transcribe(
        str(media_path),
        language=language or None,
        vad_filter=True,
        beam_size=1,
    )
    rows: list[dict[str, Any]] = []
    for seg in segments:
        raw_text = re.sub(r"\s+", " ", (seg.text or "").strip())
        if not raw_text:
            continue
        start = max(0.0, round(float(seg.start), 2))
        end = max(start + 0.4, round(float(seg.end), 2))
        if max_duration is not None and start >= max_duration:
            break
        if max_duration is not None:
            end = min(end, round(float(max_duration), 2))
        rows.append({
            "Start (s)": start,
            "End (s)": end,
            "Caption Text": raw_text,
            "Highlight Word": _suggest_highlight_word(raw_text),
        })
    return rows


def normalize_caption_rows(
    rows: Sequence[dict[str, Any]],
    *,
    max_duration: float,
) -> list[dict[str, Any]]:
    """Validate and clean caption rows coming from st.data_editor."""
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        text = str(row.get("Caption Text") or "").strip()
        if not text:
            continue
        try:
            start = float(row.get("Start (s)", 0.0))
        except (TypeError, ValueError):
            start = 0.0
        try:
            end = float(row.get("End (s)", start + 2.0))
        except (TypeError, ValueError):
            end = start + 2.0

        start = clamp(start, 0.0, max(0.0, max_duration - 0.1))
        end = clamp(end, start + 0.25, max_duration)
        highlight = str(row.get("Highlight Word") or "").strip()
        cleaned.append({
            "Start (s)": round(start, 2),
            "End (s)": round(end, 2),
            "Caption Text": text,
            "Highlight Word": highlight,
        })
    cleaned.sort(key=lambda r: (r["Start (s)"], r["End (s)"]))
    return cleaned


def _wrap_tokens_into_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_text_width: int,
    max_lines: int = 2,
) -> list[str]:
    explicit_lines = [ln.strip() for ln in text.replace("\r\n", "\n").split("\n") if ln.strip()]
    wrapped: list[str] = []
    for raw_line in explicit_lines:
        words = raw_line.split()
        if not words:
            continue
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            bbox = draw.textbbox((0, 0), candidate, font=font)
            if (bbox[2] - bbox[0]) <= max_text_width:
                current = candidate
            else:
                wrapped.append(current)
                current = word
        wrapped.append(current)
    if len(wrapped) <= max_lines:
        return wrapped
    head = wrapped[: max_lines - 1]
    tail = " ".join(wrapped[max_lines - 1 :])
    head.append(tail)
    return head


def _is_highlight_token(token: str, highlight_lower: str) -> bool:
    if not highlight_lower:
        return False
    stripped = re.sub(r"^[^\w]+|[^\w]+$", "", token).lower()
    if stripped == highlight_lower:
        return True
    # Support multi-word highlight phrase matching individual words
    highlight_parts = {re.sub(r"^[^\w]+|[^\w]+$", "", p).lower() for p in highlight_lower.split() if p.strip()}
    return bool(stripped and stripped in highlight_parts)


def render_caption_pill(
    text: str,
    *,
    highlight_word: str = "",
    output_path: str | Path | None = None,
    resolution: tuple[int, int] = (1080, 1920),
    accent_hex: str = DEFAULT_PRIMARY_ACCENT,
    text_hex: str = DEFAULT_TEXT_HEX,
    pill_rgba: tuple[int, int, int, int] = (15, 23, 42, 220),
    border_rgba: tuple[int, int, int, int] = (248, 250, 252, 60),
) -> tuple[Image.Image, dict[str, int]]:
    """Render a rounded RGBA subtitle pill locked inside the proportional social safe zone.

    Returns `(PIL.Image.Image, placement)` where placement has `{x, y, width, height, safe_zone}`.
    If `output_path` is provided, writes the transparent PNG to disk.
    """
    target_w, target_h = resolution
    zone = safe_zone_for_resolution(target_w, target_h)
    safe_w = max(120, zone["x_max"] - zone["x_min"])
    safe_h = max(48, zone["y_max"] - zone["y_min"])

    scale = (target_w / 1080.0) if target_h > target_w else (target_h / 1080.0)
    pad_x = max(16, int(round(28 * scale)))
    pad_y = max(10, int(round(16 * scale)))
    max_text_w = max(80, safe_w - 2 * pad_x)
    base_font_size = max(18, int(round((40 if target_h > target_w else 36) * scale)))

    scratch = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    draw = ImageDraw.Draw(scratch)

    font_size = base_font_size
    lines: list[str] = [text.strip() or " "]
    line_h = int(round(font_size * 1.24))
    reg_font = load_font("sans_regular", font_size)
    bold_font = load_font("sans_bold", font_size)

    while font_size >= 16:
        reg_font = load_font("sans_regular", font_size)
        bold_font = load_font("sans_bold", font_size)
        lines = _wrap_tokens_into_lines(draw, text.strip() or " ", bold_font, max_text_w, max_lines=2)
        line_widths = [draw.textbbox((0, 0), ln, font=bold_font)[2] for ln in lines]
        max_lw = max(line_widths) if line_widths else 0
        line_h = int(round(font_size * 1.24))
        total_h = line_h * len(lines) + 2 * pad_y
        if max_lw <= max_text_w and total_h <= max(safe_h * 1.45, font_size * 3.2):
            break
        font_size -= 2

    highlight_lower = highlight_word.strip().lower()
    space_w = draw.textlength(" ", font=reg_font)

    measured_lines: list[tuple[list[tuple[str, bool, float]], float]] = []
    widest_line = 0.0
    for ln in lines:
        tokens = ln.split()
        items: list[tuple[str, bool, float]] = []
        lw = 0.0
        for idx, tok in enumerate(tokens):
            is_hi = _is_highlight_token(tok, highlight_lower)
            fnt = bold_font if is_hi else reg_font
            tw = float(draw.textlength(tok, font=fnt))
            items.append((tok, is_hi, tw))
            lw += tw + (space_w if idx > 0 else 0.0)
        measured_lines.append((items, lw))
        widest_line = max(widest_line, lw)

    pill_w = min(safe_w, max(80, int(math.ceil(widest_line)) + 2 * pad_x))
    pill_h = max(40, line_h * len(lines) + 2 * pad_y)
    radius = max(12, min(pill_h // 2, int(round(24 * scale))))

    img = Image.new("RGBA", (pill_w, pill_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(
        [1, 1, pill_w - 2, pill_h - 2],
        radius=radius,
        fill=pill_rgba,
        outline=border_rgba,
        width=max(1, int(round(2 * scale))),
    )

    accent_rgb = hex_to_rgb(accent_hex) + (255,)
    white_rgb = hex_to_rgb(text_hex) + (255,)

    y_cursor = (pill_h - line_h * len(lines)) / 2.0
    for items, lw in measured_lines:
        x_cursor = (pill_w - lw) / 2.0
        for idx, (tok, is_hi, tw) in enumerate(items):
            if idx > 0:
                x_cursor += space_w
            fnt = bold_font if is_hi else reg_font
            fill = accent_rgb if is_hi else white_rgb
            # Subtle shadow for extra crispness
            d.text((x_cursor + 1, y_cursor + 1), tok, font=fnt, fill=(0, 0, 0, 140))
            d.text((x_cursor, y_cursor), tok, font=fnt, fill=fill)
            x_cursor += tw
        y_cursor += line_h

    # Anchor strictly inside proportional safe zone
    zone_center_x = (zone["x_min"] + zone["x_max"]) / 2.0
    zone_center_y = (zone["y_min"] + zone["y_max"]) / 2.0
    pos_x = int(round(zone_center_x - pill_w / 2.0))
    pos_x = int(clamp(pos_x, zone["x_min"], max(zone["x_min"], zone["x_max"] - pill_w)))
    pos_y = int(round(zone_center_y - pill_h / 2.0))
    pos_y = int(clamp(pos_y, 0, max(0, target_h - pill_h)))

    placement = {
        "x": pos_x,
        "y": pos_y,
        "width": pill_w,
        "height": pill_h,
        "safe_zone": zone,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out, format="PNG")
    return img, placement


def render_caption_preview_canvas(
    text: str,
    *,
    highlight_word: str = "",
    resolution: tuple[int, int] = (1080, 1920),
    accent_hex: str = DEFAULT_PRIMARY_ACCENT,
    bg_hex: str = DEFAULT_BG_HEX,
    preview_width: int = 360,
) -> Image.Image:
    """Render a scaled mock frame illustrating safe-zone placement of a caption pill."""
    target_w, target_h = resolution
    pill_img, placement = render_caption_pill(
        text,
        highlight_word=highlight_word,
        resolution=resolution,
        accent_hex=accent_hex,
    )
    zone = placement["safe_zone"]

    canvas = Image.new("RGBA", (target_w, target_h), hex_to_rgb(bg_hex) + (255,))
    draw = ImageDraw.Draw(canvas)

    # Subtle right-side social UI rail mock (only for vertical 9:16)
    if target_h > target_w:
        ui_x = int(round(target_w * 0.84))
        for i in range(4):
            cy = int(round(target_h * (0.56 + i * 0.085)))
            r = int(round(target_w * 0.032))
            draw.ellipse([ui_x - r, cy - r, ui_x + r, cy + r], outline=(248, 250, 252, 70), width=3)

    # Safe-zone highlight box
    draw.rectangle(
        [zone["x_min"], zone["y_min"], zone["x_max"], zone["y_max"]],
        outline=hex_to_rgb(accent_hex) + (180,),
        width=max(2, int(round(target_w * 0.004))),
    )
    label_font = load_font("sans_regular", max(14, int(round(target_w * 0.022))))
    draw.text(
        (zone["x_min"] + 8, max(8, zone["y_min"] - int(round(target_w * 0.036)))),
        f"Safe Zone ({zone['x_min']}–{zone['x_max']}px)",
        font=label_font,
        fill=hex_to_rgb(accent_hex) + (220,),
    )
    canvas.alpha_composite(pill_img, (placement["x"], placement["y"]))

    scale = preview_width / float(target_w)
    preview_h = max(120, int(round(target_h * scale)))
    return canvas.resize((preview_width, preview_h), Image.Resampling.LANCZOS).convert("RGB")


def render_title_card_png(
    output_path: str | Path,
    *,
    resolution: tuple[int, int] = (1080, 1920),
    headline: str = "AutoReel Studio",
    subtitle: str = "",
    sponsor_line: str = "",
    eyebrow: str = "",
    logo_path: str | Path | None = None,
    bg_hex: str = DEFAULT_BG_HEX,
    primary_accent_hex: str = DEFAULT_PRIMARY_ACCENT,
    secondary_accent_hex: str = DEFAULT_SECONDARY_ACCENT,
    text_hex: str = DEFAULT_TEXT_HEX,
) -> Path:
    """Render a crisp editorial Act 1 hook or Act 3 branded outro card PNG."""
    w, h = resolution
    base = Image.new("RGBA", (w, h), hex_to_rgb(bg_hex) + (255,))
    draw = ImageDraw.Draw(base)

    accent = hex_to_rgb(primary_accent_hex)
    sec = hex_to_rgb(secondary_accent_hex)
    white = hex_to_rgb(text_hex)

    # Subtle layered geometric accents (zero heavy numpy arrays)
    draw.ellipse(
        [-int(w * 0.25), -int(h * 0.12), int(w * 0.8), int(h * 0.42)],
        fill=accent + (26,),
    )
    draw.ellipse(
        [int(w * 0.35), int(h * 0.62), int(w * 1.25), int(h * 1.12)],
        fill=sec + (22,),
    )
    margin = int(round(w * 0.08))
    draw.rounded_rectangle(
        [margin // 2, margin // 2, w - margin // 2, h - margin // 2],
        radius=int(round(min(w, h) * 0.03)),
        outline=white + (34,),
        width=max(2, int(round(min(w, h) * 0.0025))),
    )

    scale = min(w, h) / 1080.0
    max_content_w = int(round(w * 0.80))
    center_x = w // 2
    y_cursor = int(round(h * 0.28))

    if logo_path and Path(logo_path).is_file():
        try:
            with Image.open(logo_path) as logo_raw:
                logo = logo_raw.convert("RGBA")
                max_logo_w = int(round(w * 0.28))
                max_logo_h = int(round(h * 0.14))
                logo.thumbnail((max_logo_w, max_logo_h), Image.Resampling.LANCZOS)
                lx = center_x - logo.width // 2
                ly = int(round(h * 0.17))
                base.alpha_composite(logo, (lx, ly))
                y_cursor = max(y_cursor, ly + logo.height + int(round(48 * scale)))
        except Exception:
            pass

    if eyebrow.strip():
        eyebrow_font = load_font("sans_bold", max(16, int(round(28 * scale))))
        eb = eyebrow.strip().upper()
        ew = draw.textlength(eb, font=eyebrow_font)
        pill_pad_x = int(round(26 * scale))
        pill_pad_y = int(round(12 * scale))
        pw = int(ew + pill_pad_x * 2)
        ph = int(round(32 * scale + pill_pad_y * 2))
        px = center_x - pw // 2
        draw.rounded_rectangle(
            [px, y_cursor, px + pw, y_cursor + ph],
            radius=ph // 2,
            fill=accent + (40,),
            outline=accent + (180,),
            width=max(1, int(round(2 * scale))),
        )
        draw.text((center_x - ew / 2.0, y_cursor + pill_pad_y), eb, font=eyebrow_font, fill=accent + (255,))
        y_cursor += ph + int(round(44 * scale))

    # Headline in serif italic for editorial polish
    head_size = max(32, int(round(84 * scale)))
    head_font = load_font("serif_italic", head_size)
    head_lines = _wrap_tokens_into_lines(draw, headline.strip() or "AutoReel Studio", head_font, max_content_w, max_lines=3)
    while head_size > 30:
        head_font = load_font("serif_italic", head_size)
        head_lines = _wrap_tokens_into_lines(draw, headline.strip() or "AutoReel Studio", head_font, max_content_w, max_lines=3)
        if max((draw.textbbox((0, 0), ln, font=head_font)[2] for ln in head_lines), default=0) <= max_content_w:
            break
        head_size -= 4

    line_step = int(round(head_size * 1.18))
    for ln in head_lines:
        lw = draw.textlength(ln, font=head_font)
        draw.text((center_x - lw / 2.0 + 2, y_cursor + 3), ln, font=head_font, fill=(0, 0, 0, 120))
        draw.text((center_x - lw / 2.0, y_cursor), ln, font=head_font, fill=white + (255,))
        y_cursor += line_step

    # Gold accent bar
    y_cursor += int(round(28 * scale))
    bar_w = int(round(130 * scale))
    bar_h = max(4, int(round(7 * scale)))
    draw.rounded_rectangle(
        [center_x - bar_w // 2, y_cursor, center_x + bar_w // 2, y_cursor + bar_h],
        radius=bar_h // 2,
        fill=accent + (255,),
    )
    y_cursor += bar_h + int(round(36 * scale))

    if subtitle.strip():
        sub_font = load_font("sans_regular", max(18, int(round(36 * scale))))
        sub_lines = _wrap_tokens_into_lines(draw, subtitle.strip(), sub_font, max_content_w, max_lines=3)
        sub_step = int(round(44 * scale))
        for ln in sub_lines:
            lw = draw.textlength(ln, font=sub_font)
            draw.text((center_x - lw / 2.0, y_cursor), ln, font=sub_font, fill=white + (215,))
            y_cursor += sub_step

    if sponsor_line.strip():
        sp_font = load_font("sans_bold", max(14, int(round(26 * scale))))
        sp_text = sponsor_line.strip()
        sp_lines = _wrap_tokens_into_lines(draw, sp_text, sp_font, max_content_w, max_lines=2)
        sp_y = h - int(round(h * 0.14))
        for ln in sp_lines:
            lw = draw.textlength(ln, font=sp_font)
            draw.text((center_x - lw / 2.0, sp_y), ln, font=sp_font, fill=accent + (235,))
            sp_y += int(round(34 * scale))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    base.convert("RGB").save(out, format="PNG")
    return out


def render_top_badge_png(
    output_path: str | Path,
    badge_text: str,
    *,
    resolution: tuple[int, int] = (1080, 1920),
    accent_hex: str = DEFAULT_PRIMARY_ACCENT,
    text_hex: str = DEFAULT_TEXT_HEX,
) -> tuple[Path, dict[str, int]]:
    """Render a sleek top context badge PNG anchored safely below the top margin."""
    w, h = resolution
    scale = min(w, h) / 1080.0
    font = load_font("sans_bold", max(14, int(round(26 * scale))))
    scratch = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scratch)
    label = badge_text.strip()
    tw = float(sd.textlength(label, font=font))
    pad_x = int(round(24 * scale))
    pad_y = int(round(12 * scale))
    dot_space = int(round(22 * scale))
    pw = min(int(round(w * 0.84)), max(120, int(math.ceil(tw + dot_space + pad_x * 2))))
    ph = max(36, int(round(32 * scale + pad_y * 2)))

    img = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    accent = hex_to_rgb(accent_hex)
    white = hex_to_rgb(text_hex)
    d.rounded_rectangle(
        [1, 1, pw - 2, ph - 2],
        radius=ph // 2,
        fill=(15, 23, 42, 215),
        outline=accent + (180,),
        width=max(1, int(round(2 * scale))),
    )
    dot_r = max(4, int(round(6 * scale)))
    dot_cx = pad_x + dot_r
    dot_cy = ph // 2
    d.ellipse([dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r], fill=accent + (255,))
    text_y = (ph - int(round(28 * scale))) // 2 - 1
    d.text((pad_x + dot_space, text_y), label, font=font, fill=white + (255,))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, format="PNG")
    x = int(round(w * 0.06)) if h > w else int(round(w * 0.04))
    y = int(round(h * 0.065)) if h > w else int(round(h * 0.05))
    return out, {"x": x, "y": y, "width": pw, "height": ph}
