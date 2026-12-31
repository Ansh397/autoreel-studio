"""Hinglish-safe subtitle helpers, lazy faster-whisper transcription, and Pillow RGBA renderers."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFilter, ImageFont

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
    sans_regular = (
        _find_font_file(
            ["Inter-Regular.ttf", "Roboto-Regular.ttf", "segoeui.ttf", "arial.ttf"],
            ["inter", "regular"],
        )
        or _find_font_file([], ["sans"])
        or _find_font_file([], ["roboto"])
        or _find_font_file([], ["arial"])
    )
    if sans_regular is None and FONTS_DIR.exists():
        non_italic = [
            p for p in sorted(FONTS_DIR.glob("*.ttf"))
            if "italic" not in p.name.lower() and "playfair" not in p.name.lower()
        ]
        if non_italic:
            sans_regular = non_italic[0]

    sans_bold = (
        _find_font_file(
            ["Inter-Bold.ttf", "Roboto-Bold.ttf", "segoeuib.ttf", "arialbd.ttf"],
            ["bold"],
        )
        or sans_regular
    )

    serif_italic = (
        _find_font_file(
            ["PlayfairDisplay-Italic.ttf", "PlayfairDisplay-SemiBoldItalic.ttf", "georgiai.ttf", "timesi.ttf"],
            ["italic"],
        )
        or sans_regular
    )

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
        "aur", "mein", "kar", "ke", "ka", "ki", "se", "ko", "bhi", "toh", "hain",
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
    """Validate and clean caption rows coming from st.data_editor or Edit Plan JSON."""
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        text = str(row.get("Caption Text") or row.get("text") or "").strip()
        if not text:
            continue
        try:
            start = float(row.get("Start (s)", row.get("start", 0.0)))
        except (TypeError, ValueError):
            start = 0.0
        try:
            end = float(row.get("End (s)", row.get("end", start + 2.0)))
        except (TypeError, ValueError):
            end = start + 2.0

        start = clamp(start, 0.0, max(0.0, max_duration - 0.1))
        end = clamp(end, start + 0.25, max_duration)
        highlight = str(row.get("Highlight Word") or row.get("highlight") or "").strip()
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
    highlight_parts = {
        re.sub(r"^[^\w]+|[^\w]+$", "", p).lower()
        for p in highlight_lower.split()
        if p.strip()
    }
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
    """Render a rounded RGBA subtitle pill locked inside the proportional social safe zone."""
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
            d.text((x_cursor + 1, y_cursor + 1), tok, font=fnt, fill=(0, 0, 0, 140))
            d.text((x_cursor, y_cursor), tok, font=fnt, fill=fill)
            x_cursor += tw
        y_cursor += line_h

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
    bg_image_path: str | Path | None = None,
    preview_width: int = 360,
) -> Image.Image:
    """Render a scaled safe-zone preview frame (uses real blurred uploaded frame if provided)."""
    target_w, target_h = resolution
    pill_img, placement = render_caption_pill(
        text,
        highlight_word=highlight_word,
        resolution=resolution,
        accent_hex=accent_hex,
    )
    zone = placement["safe_zone"]

    if bg_image_path and Path(bg_image_path).is_file():
        with Image.open(bg_image_path) as raw:
            src = raw.convert("RGB")
            src_ratio = src.width / max(1, src.height)
            tgt_ratio = target_w / max(1, target_h)
            if src_ratio > tgt_ratio:
                new_h = target_h
                new_w = int(round(new_h * src_ratio))
            else:
                new_w = target_w
                new_h = int(round(new_w / max(0.01, src_ratio)))
            src = src.resize((new_w, new_h), Image.Resampling.LANCZOS)
            left = (new_w - target_w) // 2
            top = (new_h - target_h) // 2
            cropped = src.crop((left, top, left + target_w, top + target_h))
            blurred = cropped.filter(ImageFilter.GaussianBlur(radius=14)).convert("RGBA")
            scrim = Image.new("RGBA", (target_w, target_h), (8, 12, 24, 115))
            canvas = Image.alpha_composite(blurred, scrim)
    else:
        canvas = Image.new("RGBA", (target_w, target_h), hex_to_rgb(bg_hex) + (255,))

    draw = ImageDraw.Draw(canvas)
    if target_h > target_w:
        ui_x = int(round(target_w * 0.84))
        for i in range(4):
            cy = int(round(target_h * (0.56 + i * 0.085)))
            r = int(round(target_w * 0.032))
            draw.ellipse([ui_x - r, cy - r, ui_x + r, cy + r], outline=(248, 250, 252, 70), width=3)

    draw.rectangle(
        [zone["x_min"], zone["y_min"], zone["x_max"], zone["y_max"]],
        outline=hex_to_rgb(accent_hex) + (190,),
        width=max(2, int(round(target_w * 0.004))),
    )
    label_font = load_font("sans_regular", max(14, int(round(target_w * 0.022))))
    draw.text(
        (zone["x_min"] + 8, max(8, zone["y_min"] - int(round(target_w * 0.036)))),
        f"Safe Zone ({zone['x_min']}–{zone['x_max']}px)",
        font=label_font,
        fill=hex_to_rgb(accent_hex) + (230,),
    )
    canvas.alpha_composite(pill_img, (placement["x"], placement["y"]))

    scale = preview_width / float(target_w)
    preview_h = max(120, int(round(target_h * scale)))
    return canvas.resize((preview_width, preview_h), Image.Resampling.LANCZOS).convert("RGB")


def render_title_overlay_png(
    output_path: str | Path,
    *,
    resolution: tuple[int, int] = (1080, 1920),
    headline: str = "",
    subtitle: str = "",
    sponsor_line: str = "",
    eyebrow: str = "",
    logo_path: str | Path | None = None,
    primary_accent_hex: str = DEFAULT_PRIMARY_ACCENT,
    secondary_accent_hex: str = DEFAULT_SECONDARY_ACCENT,
    text_hex: str = DEFAULT_TEXT_HEX,
) -> Path:
    """Render a transparent RGBA typography/logo overlay for Act 1 Hook & Act 3 Outro cards.

    Composited directly over a darkened, `boxblur=20:5` frame from the user's own uploaded
    photo or video — zero solid placeholder shapes and zero hardcoded text.
    """
    _ = secondary_accent_hex
    w, h = resolution
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    accent = hex_to_rgb(primary_accent_hex)
    white = hex_to_rgb(text_hex)
    scale = min(w, h) / 1080.0
    max_content_w = int(round(w * 0.80))
    center_x = w // 2
    y_cursor = int(round(h * 0.30))

    if logo_path and Path(logo_path).is_file():
        try:
            with Image.open(logo_path) as logo_raw:
                logo = logo_raw.convert("RGBA")
                logo.thumbnail((int(round(w * 0.28)), int(round(h * 0.14))), Image.Resampling.LANCZOS)
                lx = center_x - logo.width // 2
                ly = int(round(h * 0.16))
                overlay.alpha_composite(logo, (lx, ly))
                y_cursor = max(y_cursor, ly + logo.height + int(round(46 * scale)))
        except Exception:
            pass

    if eyebrow.strip():
        eyebrow_font = load_font("sans_bold", max(15, int(round(26 * scale))))
        eb = eyebrow.strip().upper()
        ew = draw.textlength(eb, font=eyebrow_font)
        pad_x = int(round(26 * scale))
        pad_y = int(round(11 * scale))
        pw = min(max_content_w, int(ew + pad_x * 2))
        ph = int(round(30 * scale + pad_y * 2))
        px = center_x - pw // 2
        draw.rounded_rectangle(
            [px, y_cursor, px + pw, y_cursor + ph],
            radius=ph // 2,
            fill=(15, 23, 42, 185),
            outline=accent + (220,),
            width=max(1, int(round(2 * scale))),
        )
        draw.text((center_x - min(ew, pw - 20) / 2.0, y_cursor + pad_y), eb, font=eyebrow_font, fill=accent + (255,))
        y_cursor += ph + int(round(40 * scale))

    if headline.strip():
        head_size = max(30, int(round(80 * scale)))
        head_font = load_font("serif_italic", head_size)
        head_lines = _wrap_tokens_into_lines(draw, headline.strip(), head_font, max_content_w, max_lines=3)
        while head_size > 28:
            head_font = load_font("serif_italic", head_size)
            head_lines = _wrap_tokens_into_lines(draw, headline.strip(), head_font, max_content_w, max_lines=3)
            if max((draw.textbbox((0, 0), ln, font=head_font)[2] for ln in head_lines), default=0) <= max_content_w:
                break
            head_size -= 4

        line_step = int(round(head_size * 1.18))
        for ln in head_lines:
            lw = draw.textlength(ln, font=head_font)
            draw.text((center_x - lw / 2.0 + 2, y_cursor + 3), ln, font=head_font, fill=(0, 0, 0, 175))
            draw.text((center_x - lw / 2.0, y_cursor), ln, font=head_font, fill=white + (255,))
            y_cursor += line_step

        y_cursor += int(round(24 * scale))
        bar_w = int(round(126 * scale))
        bar_h = max(4, int(round(6 * scale)))
        draw.rounded_rectangle(
            [center_x - bar_w // 2, y_cursor, center_x + bar_w // 2, y_cursor + bar_h],
            radius=bar_h // 2,
            fill=accent + (255,),
        )
        y_cursor += bar_h + int(round(32 * scale))

    if subtitle.strip():
        sub_font = load_font("sans_regular", max(18, int(round(36 * scale))))
        sub_lines = _wrap_tokens_into_lines(draw, subtitle.strip(), sub_font, max_content_w, max_lines=3)
        sub_step = int(round(46 * scale))
        for ln in sub_lines:
            lw = draw.textlength(ln, font=sub_font)
            draw.text((center_x - lw / 2.0 + 1, y_cursor + 2), ln, font=sub_font, fill=(0, 0, 0, 160))
            draw.text((center_x - lw / 2.0, y_cursor), ln, font=sub_font, fill=white + (235,))
            y_cursor += sub_step

    if sponsor_line.strip():
        sp_font = load_font("sans_bold", max(14, int(round(26 * scale))))
        sp_lines = _wrap_tokens_into_lines(draw, sponsor_line.strip(), sp_font, max_content_w, max_lines=2)
        sp_y = h - int(round(h * 0.14))
        for ln in sp_lines:
            lw = draw.textlength(ln, font=sp_font)
            draw.text((center_x - lw / 2.0 + 1, sp_y + 1), ln, font=sp_font, fill=(0, 0, 0, 165))
            draw.text((center_x - lw / 2.0, sp_y), ln, font=sp_font, fill=accent + (245,))
            sp_y += int(round(34 * scale))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(out, format="PNG")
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
    font = load_font("sans_bold", max(14, int(round(25 * scale))))
    scratch = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    sd = ImageDraw.Draw(scratch)
    label = badge_text.strip()
    tw = float(sd.textlength(label, font=font))
    pad_x = int(round(22 * scale))
    pad_y = int(round(11 * scale))
    dot_space = int(round(20 * scale))
    pw = min(int(round(w * 0.84)), max(110, int(math.ceil(tw + dot_space + pad_x * 2))))
    ph = max(34, int(round(30 * scale + pad_y * 2)))

    img = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    accent = hex_to_rgb(accent_hex)
    white = hex_to_rgb(text_hex)
    d.rounded_rectangle(
        [1, 1, pw - 2, ph - 2],
        radius=ph // 2,
        fill=(15, 23, 42, 215),
        outline=accent + (190,),
        width=max(1, int(round(2 * scale))),
    )
    dot_r = max(4, int(round(5 * scale)))
    dot_cx = pad_x + dot_r
    dot_cy = ph // 2
    d.ellipse([dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r], fill=accent + (255,))
    text_y = (ph - int(round(27 * scale))) // 2 - 1
    d.text((pad_x + dot_space, text_y), label, font=font, fill=white + (255,))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, format="PNG")
    x = int(round(w * 0.06)) if h > w else int(round(w * 0.04))
    y = int(round(h * 0.065)) if h > w else int(round(h * 0.05))
    return out, {"x": x, "y": y, "width": pw, "height": ph}
