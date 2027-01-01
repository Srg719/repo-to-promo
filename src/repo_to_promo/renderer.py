"""Studio 1080p30 frame renderer, voiced MP4 muxer, and 2-pass GitHub GIF exporter."""

from __future__ import annotations

import math
import re
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .audio import (
    compute_scene_durations,
    mix_studio_audio,
    mux_audio_into_mp4,
    resolve_voice,
    synthesize_scene_voices,
)
from .models import PromoScript, RenderConfig
from .themes import RGB, ThemePalette, get_theme, load_font

SCENE_DURATIONS: tuple[tuple[str, float], ...] = (
    ("hero", 5.0),
    ("pipeline", 5.5),
    ("storyboard", 5.5),
    ("showcase", 4.5),
    ("architecture", 5.0),
    ("outro", 4.5),
)

_CHAPTER_LABELS: dict[str, str] = {
    "hero": "01 Hero",
    "pipeline": "02 Pipeline",
    "storyboard": "03 Capabilities",
    "showcase": "04 Showcase",
    "architecture": "05 Architecture",
    "outro": "06 Get started",
}


@dataclass(slots=True)
class RenderResult:
    """Paths and metadata produced by a render run."""

    mp4_path: Path | None
    gif_path: Path | None
    total_frames: int
    duration_sec: float
    voiced: bool = False


@dataclass(slots=True)
class _FontSet:
    display: ImageFont.FreeTypeFont | ImageFont.ImageFont
    section_title: ImageFont.FreeTypeFont | ImageFont.ImageFont
    card_title: ImageFont.FreeTypeFont | ImageFont.ImageFont
    subtitle: ImageFont.FreeTypeFont | ImageFont.ImageFont
    body: ImageFont.FreeTypeFont | ImageFont.ImageFont
    label: ImageFont.FreeTypeFont | ImageFont.ImageFont
    mono: ImageFont.FreeTypeFont | ImageFont.ImageFont
    mono_med: ImageFont.FreeTypeFont | ImageFont.ImageFont
    mono_small: ImageFont.FreeTypeFont | ImageFont.ImageFont
    mono_tiny: ImageFont.FreeTypeFont | ImageFont.ImageFont
    button: ImageFont.FreeTypeFont | ImageFont.ImageFont
    scale: float
    use_serif: bool


def ease_out_cubic(t: float) -> float:
    """Smooth deceleration curve clamped to [0, 1]."""
    x = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - x) ** 3


def ease_out_quart(t: float) -> float:
    """Composed deceleration approximating cubic-bezier(0.22, 1, 0.36, 1)."""
    x = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - x) ** 4


def ease_in_out_cubic(t: float) -> float:
    """Symmetric easing curve for scene cross-dissolves."""
    x = max(0.0, min(1.0, t))
    return 4.0 * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def lerp_color(c1: RGB, c2: RGB, t: float) -> RGB:
    """Linearly interpolate between two RGB colors."""
    x = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * x)),
        int(round(c1[1] + (c2[1] - c1[1]) * x)),
        int(round(c1[2] + (c2[2] - c1[2]) * x)),
    )


def _step_surface(color: RGB, delta: int) -> RGB:
    """Subtle neutral surface step."""
    is_light = sum(color) > 380
    offset = -delta if is_light else delta
    return (
        max(0, min(255, color[0] + offset)),
        max(0, min(255, color[1] + offset)),
        max(0, min(255, color[2] + offset)),
    )


def _safe_glyphs(text: str) -> str:
    """Replace Unicode arrows/symbols absent from Latin WOFF2 subsets."""
    return (
        text.replace("→", "->")
        .replace("⇒", "=>")
        .replace("←", "<-")
        .replace("↔", "<->")
        .replace("✓", "")
        .replace("★", "")
        .replace("⑂", "")
    )


def _format_mmss(sec: float) -> str:
    total = max(0, int(round(sec)))
    return f"{total // 60:02d}:{total % 60:02d}"


def _build_fonts(width: int, height: int, theme: ThemePalette) -> _FontSet:
    ref = min(width, height)
    scale = max(0.14, ref / 1080.0)
    if height > width:
        scale *= 0.88
    serif = theme.display_serif
    return _FontSet(
        display=load_font(max(14, int(round(72 * scale))), display=not serif, serif=serif),
        section_title=load_font(max(12, int(round(44 * scale))), display=not serif, serif=serif),
        card_title=load_font(max(10, int(round(24 * scale))), bold=True),
        subtitle=load_font(max(9, int(round(23 * scale))), bold=False),
        body=load_font(max(8, int(round(19 * scale))), bold=False),
        label=load_font(max(8, int(round(17 * scale))), bold=True),
        mono=load_font(max(8, int(round(22 * scale))), mono=True),
        mono_med=load_font(max(8, int(round(18 * scale))), mono=True),
        mono_small=load_font(max(8, int(round(16 * scale))), mono=True),
        mono_tiny=load_font(max(7, int(round(13 * scale))), mono=True),
        button=load_font(max(8, int(round(18 * scale))), bold=True),
        scale=scale,
        use_serif=serif,
    )


def _line_height(draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont | ImageFont.ImageFont, mult: float = 1.32) -> int:
    bbox = draw.textbbox((0, 0), "Ag", font=font)
    return max(10, int(round((bbox[3] - bbox[1]) * mult)))


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: RGB,
    align: str = "center",
    pad_x: float = 0.0,
) -> None:
    """Optically center text vertically inside box using exact glyph bbox metrics."""
    x0, y0, x1, y1 = box
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    ty = y0 + ((y1 - y0) - th) / 2.0 - bbox[1]
    if align == "left":
        tx = x0 + pad_x - bbox[0]
    elif align == "right":
        tx = x1 - pad_x - tw - bbox[0]
    else:
        tx = x0 + ((x1 - x0) - tw) / 2.0 - bbox[0]
    draw.text((tx, ty), text, font=font, fill=fill)


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    max_lines: int = 3,
) -> list[str]:
    words = text.split()
    if not words or max_width <= 16:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if draw.textlength(candidate, font=font) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
            if len(lines) == max_lines:
                break
    else:
        lines.append(current)

    if len(lines) > max_lines:
        lines = lines[:max_lines]
    if len(lines) == max_lines and len(" ".join(lines).split()) < len(words):
        last = lines[-1]
        while last and draw.textlength(f"{last}...", font=font) > max_width:
            last = last[:-1].rstrip()
        lines[-1] = f"{last}..." if last else "..."
    return lines


def _fit_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    base_size: int,
    min_size: int = 10,
    mono: bool = False,
    display: bool = False,
    serif: bool = False,
    bold: bool = False,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Dynamically shrink font so long commands or repo names fit cleanly without truncation."""
    size = max(min_size, int(base_size))
    while size > min_size:
        font = load_font(size, bold=bold, mono=mono, display=display, serif=serif)
        if draw.textlength(text, font=font) <= max_width:
            return font
        size = max(min_size, int(size - max(1, size * 0.08)))
    return load_font(min_size, bold=bold, mono=mono, display=display, serif=serif)


def _fit_chars(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> str:
    if not text or max_width <= 8:
        return ""
    if draw.textlength(text, font=font) <= max_width:
        return text
    ellipsis = "..."
    if draw.textlength(ellipsis, font=font) > max_width:
        return ""
    lo, hi = 0, len(text)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].rstrip() + ellipsis
        if draw.textlength(candidate, font=font) <= max_width:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best or ellipsis


@lru_cache(maxsize=256)
def _aa_rounded_rect_patch(
    w: int,
    h: int,
    radius: int,
    fill: tuple[int, int, int, int] | None,
    outline: tuple[int, int, int, int] | None,
    outline_w: int,
) -> Image.Image:
    """Render a 2x-supersampled anti-aliased rounded rectangle RGBA patch."""
    ss = 2
    pw, ph = max(2, w * ss), max(2, h * ss)
    patch = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch)
    rad = min(radius * ss, min(pw, ph) // 2)
    ow = max(1, outline_w * ss) if outline is not None else 0
    inset = ow / 2.0 if ow else 0.0
    d.rounded_rectangle(
        (inset, inset, pw - 1 - inset, ph - 1 - inset),
        radius=rad,
        fill=fill,
        outline=outline,
        width=ow,
    )
    return patch.resize((max(1, w), max(1, h)), Image.Resampling.LANCZOS)


def _draw_aa_rect(
    canvas: Image.Image,
    box: tuple[float, float, float, float],
    radius: float,
    fill: RGB | tuple[int, int, int, int] | None = None,
    outline: RGB | tuple[int, int, int, int] | None = None,
    outline_w: int = 1,
) -> None:
    x0, y0, x1, y1 = int(round(box[0])), int(round(box[1])), int(round(box[2])), int(round(box[3]))
    w, h = x1 - x0, y1 - y0
    if w < 2 or h < 2:
        return
    fill_rgba = None if fill is None else (fill if len(fill) == 4 else (*fill, 255))
    out_rgba = None if outline is None else (outline if len(outline) == 4 else (*outline, 255))
    rad = max(0, int(round(radius)))
    patch = _aa_rounded_rect_patch(w, h, rad, fill_rgba, out_rgba, max(1, outline_w))
    canvas.paste(patch, (x0, y0), patch)


def _draw_check_icon(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    size: float,
    color: RGB,
    width_px: int = 2,
    progress: float = 1.0,
) -> None:
    clamped = max(0.0, min(1.0, progress))
    if clamped <= 0.02:
        return
    x0 = cx - size * 0.45
    y0 = cy - size * 0.42
    p1 = (x0, y0 + size * 0.50)
    p2 = (x0 + size * 0.34, y0 + size * 0.84)
    p3 = (x0 + size * 0.92, y0 + size * 0.14)
    w_px = max(2, int(round(width_px)))
    if clamped <= 0.42:
        loc = clamped / 0.42
        draw.line([p1, (p1[0] + (p2[0] - p1[0]) * loc, p1[1] + (p2[1] - p1[1]) * loc)], fill=color, width=w_px)
    elif clamped < 0.99:
        loc = (clamped - 0.42) / 0.58
        draw.line([p1, p2, (p2[0] + (p3[0] - p2[0]) * loc, p2[1] + (p3[1] - p2[1]) * loc)], fill=color, width=w_px)
    else:
        draw.line([p1, p2, p3], fill=color, width=w_px, joint="curve")


def _draw_spinner_arc(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    angle_deg: float,
    color: RGB,
    width_px: int = 2,
) -> None:
    draw.arc(
        (cx - radius, cy - radius, cx + radius, cy + radius),
        start=angle_deg,
        end=angle_deg + 240.0,
        fill=color,
        width=max(2, width_px),
    )


def _draw_star_icon(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    fill: RGB,
) -> None:
    pts: list[tuple[float, float]] = []
    inner = radius * 0.44
    for i in range(10):
        angle = math.radians(-90 + i * 36)
        r = radius if i % 2 == 0 else inner
        pts.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    draw.polygon(pts, fill=fill)


def _draw_clipped_text(
    canvas: Image.Image,
    pos: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: RGB,
    reveal_t: float,
) -> None:
    """Reveal text rising cleanly out of an invisible baseline clip mask."""
    if not text:
        return
    t = ease_out_quart(max(0.0, min(1.0, reveal_t)))
    if t <= 0.01:
        return
    if t >= 0.99:
        ImageDraw.Draw(canvas).text(pos, text, font=font, fill=fill)
        return
    probe = ImageDraw.Draw(canvas)
    bbox = probe.textbbox((0, 0), text, font=font)
    tw = max(4, int(math.ceil(bbox[2] - bbox[0])) + 6)
    th = max(4, int(math.ceil(bbox[3] - bbox[1])) + 6)
    y_off = int((1.0 - t) * th * 0.65)
    alpha = int(255 * min(1.0, t * 1.45))

    strip = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    ImageDraw.Draw(strip).text((-bbox[0] + 3, -bbox[1] + 3 + y_off), text, font=font, fill=(*fill, alpha))
    canvas.paste(strip, (int(round(pos[0] + bbox[0] - 3)), int(round(pos[1] + bbox[1] - 3))), strip)


@lru_cache(maxsize=16)
def _load_repo_icon(icon_path_str: str, size: int) -> Image.Image | None:
    try:
        img = Image.open(icon_path_str).convert("RGBA")
        return img.resize((size, size), Image.Resampling.LANCZOS)
    except Exception:
        return None


def _draw_repo_mark(
    canvas: Image.Image,
    x: int,
    y: int,
    size: int,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
) -> None:
    """Draw the repo's real icon PNG or a crisp geometric monogram badge."""
    radius = max(4, int(round(size * 0.22)))
    if script.icon_path is not None and script.icon_path.is_file():
        icon = _load_repo_icon(str(script.icon_path), max(8, int(round(size * 0.78))))
        if icon is not None:
            _draw_aa_rect(canvas, (x, y, x + size, y + size), radius, fill=theme.card_bg, outline=theme.card_border, outline_w=1)
            ox = x + (size - icon.width) // 2
            oy = y + (size - icon.height) // 2
            canvas.paste(icon, (ox, oy), icon)
            return

    _draw_aa_rect(canvas, (x, y, x + size, y + size), radius, fill=theme.raised_bg, outline=theme.card_border, outline_w=1)
    d = ImageDraw.Draw(canvas)
    initials = "".join(part[0] for part in re.split(r"[-_ ]+", script.repo_name) if part)[:2].upper() or "R"
    mf = load_font(max(8, int(round(size * 0.44))), bold=True)
    _draw_centered_text(d, (x, y, x + size, y + size), initials, mf, theme.accent_primary)


def _draw_chip(
    canvas: Image.Image,
    x: float,
    y: float,
    label: str,
    theme: ThemePalette,
    fonts: _FontSet,
    height_px: int | None = None,
    fill: RGB | None = None,
    border: RGB | None = None,
    fg: RGB | None = None,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None = None,
) -> float:
    """Draw a bordered quiet mono chip and return its pixel width."""
    s = fonts.scale
    use_font = font or fonts.mono_small
    h = height_px if height_px is not None else max(18, int(round(36 * s)))
    pad_x = max(8, int(round(14 * s)))
    d = ImageDraw.Draw(canvas)
    tw = d.textlength(label, font=use_font)
    w = max(int(round(tw + pad_x * 2)), h)
    _draw_aa_rect(
        canvas,
        (x, y, x + w, y + h),
        radius=max(4, int(round(6 * s))),
        fill=fill or theme.badge_bg,
        outline=border or theme.card_border,
        outline_w=1,
    )
    _draw_centered_text(ImageDraw.Draw(canvas), (x, y, x + w, y + h), label, use_font, fg or theme.badge_text)
    return float(w)


def _draw_cmd_box(
    canvas: Image.Image,
    box: tuple[float, float, float, float],
    cmd_text: str,
    theme: ThemePalette,
    fonts: _FontSet,
    progress: float = 1.0,
    show_cursor: bool = False,
    status_line: str = "",
    status_ok: bool = False,
    status_fade: float = 1.0,
    base_mono_size: int | None = None,
) -> None:
    """Draw a crisp command input bar with auto-fitted font so commands never truncate."""
    s = fonts.scale
    x0, y0, x1, y1 = box
    rad = max(6, int(round(12 * s)))
    _draw_aa_rect(canvas, box, rad, fill=theme.terminal_bg, outline=theme.card_border, outline_w=1)
    d = ImageDraw.Draw(canvas)

    pad_x = max(10, int(round(22 * s)))
    prompt = "$ "
    avail = max(40, int(x1 - x0 - pad_x * 2))
    target_px = base_mono_size if base_mono_size is not None else max(10, int(round(22 * s)))
    font = _fit_font(d, prompt + cmd_text, avail - int(round(14 * s)), target_px, min_size=max(8, int(round(11 * s))), mono=True)

    typed_len = max(0, min(len(cmd_text), int(round(len(cmd_text) * progress))))
    shown = cmd_text[:typed_len]
    prompt_w = d.textlength(prompt, font=font)

    if status_line:
        mid_y = y0 + (y1 - y0) * 0.36
        lh = _line_height(d, font, 1.15)
        cmd_box = (x0 + pad_x, mid_y - lh * 0.5, x1 - pad_x, mid_y + lh * 0.5)
    else:
        cmd_box = (x0 + pad_x, y0, x1 - pad_x, y1)

    _draw_centered_text(d, cmd_box, prompt, font, theme.accent_secondary, align="left")
    _draw_centered_text(
        d,
        (x0 + pad_x + prompt_w, cmd_box[1], x1 - pad_x, cmd_box[3]),
        shown,
        font,
        theme.terminal_text,
        align="left",
    )

    if show_cursor:
        cx = x0 + pad_x + prompt_w + d.textlength(shown, font=font) + max(2, int(round(4 * s)))
        bbox = d.textbbox((0, 0), "A", font=font)
        ch = max(8, bbox[3] - bbox[1] + 4)
        cy = (cmd_box[1] + cmd_box[3]) / 2.0 - ch / 2.0
        cw = max(3, int(round(ch * 0.42)))
        if cx + cw < x1 - pad_x * 0.5:
            d.rectangle((cx, cy, cx + cw, cy + ch), fill=theme.accent_primary)

    if status_line and status_fade > 0.02:
        sf = fonts.mono_small
        fg = lerp_color(theme.terminal_bg, theme.terminal_green if status_ok else theme.text_secondary, status_fade)
        sy = y0 + (y1 - y0) * 0.69
        slh = _line_height(d, sf, 1.1)
        clean_status = _fit_chars(d, status_line, sf, avail)
        _draw_centered_text(
            d,
            (x0 + pad_x, sy - slh * 0.5, x1 - pad_x, sy + slh * 0.5),
            clean_status,
            sf,
            fg,
            align="left",
        )


def _draw_bg(width: int, height: int, theme: ThemePalette) -> Image.Image:
    return Image.new("RGB", (width, height), theme.bg_top)


@lru_cache(maxsize=4)
def _build_grain_array(width: int, height: int, strength: float) -> np.ndarray:
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, strength * 255.0, (height, width, 1)).astype(np.float32)
    return np.repeat(noise, 3, axis=2)


def _apply_film_grain(img: Image.Image, strength: float) -> Image.Image:
    if strength <= 0.0005:
        return img
    arr = np.asarray(img, dtype=np.float32)
    grain = _build_grain_array(img.width, img.height, strength)
    out = np.clip(arr + grain, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def _draw_horizon_datum(canvas: Image.Image, theme: ThemePalette, y_ratio: float = 0.68) -> None:
    """In anthropic mode, maintain a single locked hairline horizon across every frame."""
    if not theme.locked_horizon:
        return
    w, h = canvas.size
    y = int(round(h * y_ratio))
    d = ImageDraw.Draw(canvas)
    datum_c = lerp_color(theme.bg_top, theme.card_border, 0.65)
    d.line((0, y, w, y), fill=datum_c, width=1)


def _draw_cinema_footer(
    canvas: Image.Image,
    scene_name: str,
    elapsed_sec: float,
    total_sec: float,
    theme: ThemePalette,
    fonts: _FontSet,
) -> None:
    """Persistent studio footer: hairline rule, gliding accent bar, chapter label, and timecode."""
    w, h = canvas.size
    s = fonts.scale
    footer_h = max(22, int(round(60 * s)))
    y_line = h - footer_h
    margin_x = max(16, int(round(112 * s))) if w >= h else max(16, int(round(64 * s)))
    d = ImageDraw.Draw(canvas)

    # Clear footer strip so scenes never bleed underneath
    d.rectangle((0, y_line, w, h), fill=theme.bg_top)
    d.line((0, y_line, w, y_line), fill=theme.card_border, width=1)

    prog = max(0.0, min(1.0, elapsed_sec / max(0.01, total_sec)))
    bar_h = max(2, int(round(3 * s)))
    bar_w = int(round(w * prog))
    if bar_w > 0:
        d.rectangle((0, y_line - bar_h // 2, bar_w, y_line + (bar_h - bar_h // 2)), fill=theme.accent_primary)

    chapter = _CHAPTER_LABELS.get(scene_name, "")
    tc = f"{_format_mmss(elapsed_sec)} / {_format_mmss(total_sec)}"
    f_box = (margin_x, y_line + 1, w - margin_x, h)
    _draw_centered_text(d, f_box, chapter, fonts.mono_tiny, theme.text_muted, align="left")
    _draw_centered_text(d, f_box, tc, fonts.mono_tiny, theme.text_muted, align="right")


def _draw_scene_header(
    canvas: Image.Image,
    title: str,
    right_label: str,
    margin_x: int,
    top_y: int,
    theme: ThemePalette,
    fonts: _FontSet,
    reveal_t: float,
) -> int:
    w = canvas.width
    d = ImageDraw.Draw(canvas)
    max_title_w = int(w - margin_x * 2 - (d.textlength(right_label, font=fonts.mono_small) + 24 if right_label else 0))
    t_font = _fit_font(
        d,
        title,
        max(80, max_title_w),
        max(12, int(round(44 * fonts.scale))),
        min_size=max(10, int(round(20 * fonts.scale))),
        display=not fonts.use_serif,
        serif=fonts.use_serif,
    )
    _draw_clipped_text(canvas, (margin_x, top_y), title, t_font, theme.text_primary, reveal_t)
    lh = _line_height(d, t_font, 1.15)
    if right_label and reveal_t > 0.05:
        fg = lerp_color(theme.bg_top, theme.text_muted, ease_out_quart(reveal_t))
        _draw_centered_text(
            d,
            (margin_x, top_y, w - margin_x, top_y + lh),
            right_label,
            fonts.mono_small,
            fg,
            align="right",
        )
    return top_y + lh


# ---------------------------------------------------------------------------
# Scene 1: Hero (Identity + Display Headline + Command + Live Preview Card)
# ---------------------------------------------------------------------------
def _draw_mini_repo_preview(
    canvas: Image.Image,
    box: tuple[float, float, float, float],
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    reveal_t: float,
) -> None:
    """Render a crisp live miniature preview card of the repository."""
    if reveal_t <= 0.03:
        return
    s = fonts.scale
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 100 or h < 70:
        return
    rad = max(6, int(round(14 * s)))
    _draw_aa_rect(canvas, box, rad, fill=theme.card_bg, outline=theme.card_border, outline_w=1)
    d = ImageDraw.Draw(canvas)

    pad = max(12, int(round(26 * s)))
    # Top tiny meta bar
    bar_y = y0 + pad * 0.72
    d.text((x0 + pad, bar_y), script.full_name, font=fonts.mono_tiny, fill=theme.text_muted)
    stats_right = script.meta_chips[0] if script.meta_chips else ""
    if stats_right:
        sw = d.textlength(stats_right, font=fonts.mono_tiny)
        d.text((x1 - pad - sw, bar_y), stats_right, font=fonts.mono_tiny, fill=theme.text_muted)

    # Split inner area: left text, right mini terminal/code window
    inner_y0 = bar_y + _line_height(d, fonts.mono_tiny, 1.55)
    inner_h = y1 - pad * 0.75 - inner_y0
    left_w = (w - pad * 2) * 0.50
    mini_x0 = x0 + pad + left_w + pad * 0.65
    mini_w = x1 - pad - mini_x0

    # Left repo name + concise tagline + chips
    title_f = _fit_font(d, script.repo_name, int(left_w), max(10, int(round(34 * s))), min_size=10, display=not fonts.use_serif, serif=fonts.use_serif)
    d.text((x0 + pad, inner_y0 + inner_h * 0.14), script.repo_name, font=title_f, fill=theme.text_primary)
    tlh = _line_height(d, title_f, 1.2)
    desc_lines = _wrap_text(d, script.tagline, fonts.mono_tiny, int(left_w), max_lines=3)
    dlh = _line_height(d, fonts.mono_tiny, 1.35)
    dy = inner_y0 + inner_h * 0.14 + tlh + max(4, int(round(8 * s)))
    for i, ln in enumerate(desc_lines):
        if dy + (i + 1) * dlh < y1 - pad * 0.8:
            d.text((x0 + pad, dy + i * dlh), ln, font=fonts.mono_tiny, fill=theme.text_secondary)

    # Right inner terminal/code snapshot
    if mini_w > 60 and inner_h > 44:
        m_box = (mini_x0, inner_y0 + inner_h * 0.06, x1 - pad, y1 - pad * 0.85)
        _draw_aa_rect(canvas, m_box, max(4, int(round(8 * s))), fill=theme.terminal_bg, outline=theme.card_border, outline_w=1)
        md = ImageDraw.Draw(canvas)
        mpad = max(8, int(round(14 * s)))
        preview_lines = script.code_snippet[:4] if script.code_snippet else [
            f"$ {script.install_cmd}",
            f"$ {script.run_cmd}",
            "  Ready",
        ]
        plh = _line_height(md, fonts.mono_tiny, 1.45)
        for i, pl in enumerate(preview_lines[:4]):
            py = m_box[1] + mpad + i * plh
            if py + plh > m_box[3] - mpad * 0.3:
                break
            clean_pl = _safe_glyphs(pl)
            color = theme.accent_secondary if clean_pl.strip().startswith("$") else theme.text_secondary
            p_avail = int(m_box[2] - m_box[0] - mpad * 2)
            pf = _fit_font(md, clean_pl, p_avail, max(8, int(round(12 * s))), min_size=max(7, int(round(9 * s))), mono=True)
            md.text((m_box[0] + mpad, py), _fit_chars(md, clean_pl, pf, p_avail), font=pf, fill=color)


def _render_hero_scene(
    canvas: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> None:
    w, h = canvas.size
    s = fonts.scale
    is_wide = w > h
    margin_x = max(18, int(round(112 * s))) if is_wide else max(16, int(round(68 * s)))
    footer_h = max(22, int(round(60 * s)))
    usable_h = h - footer_h

    d = ImageDraw.Draw(canvas)
    e1 = ease_out_quart(min(1.0, scene_t / 0.22))
    e_cmd = ease_out_quart(max(0.0, min(1.0, (scene_t - 0.06) / 0.24)))
    e_prev = ease_out_quart(max(0.0, min(1.0, (scene_t - 0.26) / 0.28)))
    rise = max(4, int(round(16 * s)))

    if is_wide:
        left_w = int(round((w - margin_x * 2) * 0.44))
        left_x = margin_x
        right_x = margin_x + left_w + int(round(64 * s))
        right_w = w - margin_x - right_x
        content_top = int(usable_h * 0.26)
    else:
        left_w = w - margin_x * 2
        left_x = margin_x
        right_x = margin_x
        right_w = left_w
        content_top = int(usable_h * 0.11)

    # Row 1: Repo mark + name + version
    mark_size = max(20, int(round(56 * s)))
    if e1 > 0.04:
        _draw_repo_mark(canvas, left_x, content_top, mark_size, script, theme, fonts)
        name_x = left_x + mark_size + max(8, int(round(16 * s)))
        d = ImageDraw.Draw(canvas)
        name_lh = _line_height(d, fonts.card_title, 1.1)
        _draw_clipped_text(canvas, (name_x, content_top + mark_size * 0.10), script.repo_name, fonts.card_title, theme.text_primary, e1)
        sub_tag = script.version or script.full_name.split("/")[0]
        _draw_clipped_text(
            canvas,
            (name_x, content_top + mark_size * 0.10 + name_lh),
            sub_tag,
            fonts.mono_tiny,
            theme.text_muted,
            max(0.0, (scene_t - 0.04) / 0.20),
        )

    # Row 2: Display headline
    head_y = content_top + mark_size + max(12, int(round(36 * s)))
    headline = script.headline or script.repo_name
    h_font = _fit_font(
        d,
        headline,
        left_w,
        max(14, int(round((72 if is_wide else 62) * s))),
        min_size=max(12, int(round(28 * s))),
        display=not fonts.use_serif,
        serif=fonts.use_serif,
    )
    h_lines = _wrap_text(d, headline, h_font, left_w, max_lines=3)
    if len(h_lines) >= 3 and is_wide:
        smaller = max(12, int(round(58 * s)))
        h_font = load_font(smaller, display=not fonts.use_serif, serif=fonts.use_serif)
        h_lines = _wrap_text(d, headline, h_font, left_w, max_lines=3)
    hlh = _line_height(d, h_font, 1.08)
    for idx, line in enumerate(h_lines):
        lt = max(0.0, min(1.0, (scene_t - 0.06 - idx * 0.05) / 0.24))
        _draw_clipped_text(canvas, (left_x, head_y + idx * hlh), line, h_font, theme.text_primary, lt)

    # Row 3: Subtitle
    sub_y = head_y + len(h_lines) * hlh + max(10, int(round(26 * s)))
    sub_text = script.subtitle or script.tagline
    sub_lines = _wrap_text(d, sub_text, fonts.subtitle, left_w, max_lines=3)
    slh = _line_height(d, fonts.subtitle, 1.38)
    for idx, line in enumerate(sub_lines):
        lt = max(0.0, min(1.0, (scene_t - 0.14 - idx * 0.04) / 0.24))
        _draw_clipped_text(canvas, (left_x, sub_y + idx * slh), line, fonts.subtitle, theme.text_secondary, lt)

    # Row 4: 3 bordered mono meta chips
    chip_y = sub_y + len(sub_lines) * slh + max(12, int(round(32 * s)))
    chip_t = ease_out_quart(max(0.0, min(1.0, (scene_t - 0.22) / 0.22)))
    if chip_t > 0.05:
        cx = float(left_x)
        chip_gap = max(6, int(round(12 * s)))
        for chip in script.meta_chips[:3]:
            cw = _draw_chip(canvas, cx, chip_y, chip, theme, fonts)
            cx += cw + chip_gap
            if cx > left_x + left_w + 40:
                break

    # Right column (or stacked lower block on 9:16 / 1:1)
    cmd_h = max(36, int(round(112 * s)))
    if is_wide:
        cmd_y = int(usable_h * 0.22) + int((1.0 - e_cmd) * rise)
        prev_y = cmd_y + cmd_h + max(14, int(round(28 * s)))
        prev_h = min(int(usable_h * 0.44), usable_h - prev_y - max(20, int(round(60 * s))))
    else:
        cmd_y = int(chip_y + int(round(36 * s)) + max(18, int(round(44 * s)))) + int((1.0 - e_cmd) * rise)
        prev_y = cmd_y + cmd_h + max(14, int(round(24 * s)))
        prev_h = min(int(usable_h * 0.34), usable_h - prev_y - max(18, int(round(44 * s))))

    if e_cmd > 0.04 and right_w > 80 and prev_y < usable_h - 40:
        type_p = max(0.0, min(1.0, (scene_t - 0.12) / 0.32))
        show_status = scene_t >= 0.48
        status_fade = max(0.0, min(1.0, (scene_t - 0.48) / 0.14))
        blink = int(scene_t * 10.0) % 2 == 0
        hero_status = f"Ready in 0.4s · {script.repo_url}"
        _draw_cmd_box(
            canvas,
            (right_x, cmd_y, right_x + right_w, cmd_y + cmd_h),
            script.run_cmd if len(script.run_cmd) <= 58 else script.install_cmd,
            theme,
            fonts,
            progress=type_p,
            show_cursor=(type_p < 1.0 or (scene_t < 0.72 and blink)),
            status_line=hero_status if show_status else "",
            status_ok=True,
            status_fade=status_fade,
        )

    if e_prev > 0.04 and prev_h >= 80:
        py_shift = int((1.0 - e_prev) * rise)
        _draw_mini_repo_preview(
            canvas,
            (right_x, prev_y + py_shift, right_x + right_w, prev_y + prev_h + py_shift),
            script,
            theme,
            fonts,
            e_prev,
        )


# ---------------------------------------------------------------------------
# Scene 2: Pipeline (4 Numbered Steps + Live Feature Preview Panel)
# ---------------------------------------------------------------------------
def _render_pipeline_scene(
    canvas: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> None:
    w, h = canvas.size
    s = fonts.scale
    is_wide = w > h
    margin_x = max(18, int(round(112 * s))) if is_wide else max(16, int(round(64 * s)))
    top_y = max(18, int(round(78 * s))) if is_wide else max(18, int(round(64 * s)))
    footer_h = max(22, int(round(60 * s)))
    usable_h = h - footer_h

    right_hint = f"{script.stats.get('language', 'Code')} · {script.stats.get('license', 'Open source')}"
    after_hdr = _draw_scene_header(
        canvas,
        "One command, zero manual setup",
        right_hint,
        margin_x,
        top_y,
        theme,
        fonts,
        scene_t / 0.22,
    )

    body_top = after_hdr + max(14, int(round(44 * s)))
    body_bottom = usable_h - max(20, int(round(56 * s)))
    body_h = body_bottom - body_top

    if is_wide:
        gap_x = max(16, int(round(48 * s)))
        left_w = int((w - margin_x * 2 - gap_x) * 0.46)
        left_x0, left_x1 = margin_x, margin_x + left_w
        right_x0, right_x1 = left_x1 + gap_x, w - margin_x
        cmd_h = max(32, int(round(78 * s)))
        cmd_box = (left_x0, body_top, left_x1, body_top + cmd_h)
        steps_top = body_top + cmd_h + max(12, int(round(28 * s)))
        steps_h = body_bottom - steps_top
        preview_box = (right_x0, body_top, right_x1, body_bottom - int(round(42 * s)))
    else:
        left_x0, left_x1 = margin_x, w - margin_x
        cmd_h = max(30, int(round(72 * s)))
        cmd_box = (left_x0, body_top, left_x1, body_top + cmd_h)
        steps_top = body_top + cmd_h + max(10, int(round(22 * s)))
        steps_h = int(body_h * 0.48)
        preview_top = steps_top + steps_h + max(14, int(round(26 * s)))
        right_x0, right_x1 = left_x0, left_x1
        preview_box = (right_x0, preview_top, right_x1, body_bottom - int(round(32 * s)))

    # Left: live command box
    type_p = max(0.0, min(1.0, (scene_t - 0.04) / 0.24))
    blink = int(scene_t * 10.0) % 2 == 0
    _draw_cmd_box(
        canvas,
        cmd_box,
        script.run_cmd if len(script.run_cmd) <= 52 else script.install_cmd,
        theme,
        fonts,
        progress=type_p,
        show_cursor=(type_p < 1.0 or (scene_t < 0.85 and blink)),
    )

    # Left: 4 numbered pipeline rows (pending -> active -> done)
    steps = script.pipeline_steps[:4]
    while len(steps) < 4:
        steps.append(("Ready", "Workflow step completed"))
    gap_y = max(6, int(round(12 * s)))
    row_h = max(24, (steps_h - gap_y * 3) / 4.0)
    thresholds = (0.28, 0.46, 0.64, 0.80)

    for idx, (title, detail) in enumerate(steps):
        ry0 = steps_top + idx * (row_h + gap_y)
        ry1 = ry0 + row_h
        done = scene_t >= thresholds[idx]
        active = (not done) and (idx == 0 and scene_t >= 0.14 or idx > 0 and scene_t >= thresholds[idx - 1])
        bg = theme.raised_bg if active else theme.card_bg
        border = theme.accent_primary if active else theme.card_border
        _draw_aa_rect(canvas, (left_x0, ry0, left_x1, ry1), max(6, int(round(10 * s))), fill=bg, outline=border, outline_w=1)

        d = ImageDraw.Draw(canvas)
        pad_x = max(10, int(round(20 * s)))
        num_txt = f"0{idx + 1}"
        num_color = theme.accent_secondary if done else (theme.accent_primary if active else theme.text_muted)
        num_w = d.textlength("04", font=fonts.mono_small)
        _draw_centered_text(d, (left_x0 + pad_x, ry0, left_x0 + pad_x + num_w + 4, ry1), num_txt, fonts.mono_small, num_color, align="left")

        status_txt = "done" if done else ("running" if active else "pending")
        sw = d.textlength("running", font=fonts.mono_tiny)
        tx0 = left_x0 + pad_x + num_w + max(10, int(round(20 * s)))
        tx1 = left_x1 - pad_x - sw - max(8, int(round(14 * s)))

        t_lh = _line_height(d, fonts.label, 1.15)
        d_lh = _line_height(d, fonts.mono_tiny, 1.15)
        block_h = t_lh + d_lh + 2
        by = ry0 + (row_h - block_h) / 2.0
        d.text((tx0, by), _fit_chars(d, title, fonts.label, int(tx1 - tx0)), font=fonts.label, fill=theme.text_primary)
        d.text((tx0, by + t_lh + 2), _fit_chars(d, detail, fonts.mono_tiny, int(tx1 - tx0)), font=fonts.mono_tiny, fill=theme.text_secondary)

        # Status badge right (with drawn vector checkmark when done)
        if done:
            chk_x = left_x1 - pad_x - d.textlength("done", font=fonts.mono_tiny) - max(10, int(round(18 * s)))
            _draw_check_icon(d, chk_x, (ry0 + ry1) / 2.0, max(8, int(round(12 * s))), theme.accent_secondary, width_px=2)
            _draw_centered_text(d, (tx1, ry0, left_x1 - pad_x, ry1), "done", fonts.mono_tiny, theme.accent_secondary, align="right")
        else:
            st_color = theme.accent_primary if active else theme.text_muted
            _draw_centered_text(d, (tx1, ry0, left_x1 - pad_x, ry1), status_txt, fonts.mono_tiny, st_color, align="right")

    # Right: Live preview panel showing actual extracted features
    if preview_box[3] - preview_box[1] >= 80:
        _draw_aa_rect(canvas, preview_box, max(8, int(round(14 * s))), fill=theme.card_bg, outline=theme.card_border, outline_w=1)
        d = ImageDraw.Draw(canvas)
        ppad = max(14, int(round(28 * s)))
        hdr_y = preview_box[1] + ppad * 0.85
        d.text((preview_box[0] + ppad, hdr_y), "Live output", font=fonts.mono_tiny, fill=theme.text_muted)
        sub_h = hdr_y + _line_height(d, fonts.mono_tiny, 1.35)
        p_title_f = _fit_font(d, f"Inside {script.repo_name}", int(preview_box[2] - preview_box[0] - ppad * 2), max(12, int(round(30 * s))), min_size=12, display=not fonts.use_serif, serif=fonts.use_serif)
        d.text((preview_box[0] + ppad, sub_h), f"Inside {script.repo_name}", font=p_title_f, fill=theme.text_primary)

        inner_y0 = sub_h + _line_height(d, p_title_f, 1.45)
        inner_y1 = preview_box[3] - ppad * 0.85
        inner_box = (preview_box[0] + ppad, inner_y0, preview_box[2] - ppad, inner_y1)
        if inner_y1 - inner_y0 >= 60:
            _draw_aa_rect(canvas, inner_box, max(6, int(round(10 * s))), fill=theme.terminal_bg, outline=theme.card_border, outline_w=1)
            f_list = script.features[:3]
            f_row_h = (inner_y1 - inner_y0) / 3.0
            for idx, (ft, fd) in enumerate(f_list):
                fry0 = inner_y0 + idx * f_row_h
                fry1 = fry0 + f_row_h
                lit = scene_t >= (0.28 + idx * 0.18)
                if idx > 0:
                    ImageDraw.Draw(canvas).line((inner_box[0], fry0, inner_box[2], fry0), fill=theme.card_border, width=1)
                if lit:
                    _draw_aa_rect(
                        canvas,
                        (inner_box[0] + 4, fry0 + 4, inner_box[2] - 4, fry1 - 4),
                        max(4, int(round(6 * s))),
                        fill=theme.raised_bg,
                    )
                    # Accent left tick
                    tick_h = max(10, int(f_row_h * 0.44))
                    ty = fry0 + (f_row_h - tick_h) / 2.0
                    ImageDraw.Draw(canvas).rectangle((inner_box[0], ty, inner_box[0] + max(2, int(round(3 * s))), ty + tick_h), fill=theme.accent_primary)
                dd = ImageDraw.Draw(canvas)
                fpx = inner_box[0] + max(10, int(round(20 * s)))
                nw = dd.textlength("03", font=fonts.mono_small)
                dd.text((fpx, fry0 + (f_row_h - _line_height(dd, fonts.mono_small, 1.0)) / 2.0 - 1), f"0{idx + 1}", font=fonts.mono_small, fill=theme.accent_primary if lit else theme.text_muted)
                tx_start = fpx + nw + max(10, int(round(18 * s)))
                avail_w = inner_box[2] - max(10, int(round(18 * s))) - tx_start
                t_fg = theme.text_primary if lit else theme.text_secondary
                dd.text((tx_start, fry0 + f_row_h * 0.24), _fit_chars(dd, ft, fonts.label, int(avail_w)), font=fonts.label, fill=t_fg)
                dd.text((tx_start, fry0 + f_row_h * 0.56), _fit_chars(dd, fd, fonts.mono_tiny, int(avail_w)), font=fonts.mono_tiny, fill=theme.text_muted)

        # Caption under preview box
        cap_y = preview_box[3] + max(8, int(round(16 * s)))
        cd = ImageDraw.Draw(canvas)
        cd.text((preview_box[0], cap_y), "Actual extracted repo highlights", font=fonts.mono_tiny, fill=theme.text_muted)
        spec_txt = f"{w} x {h}"
        sw = cd.textlength(spec_txt, font=fonts.mono_tiny)
        cd.text((preview_box[2] - sw, cap_y), spec_txt, font=fonts.mono_tiny, fill=theme.text_muted)


# ---------------------------------------------------------------------------
# Scene 3: Storyboard / Capabilities Filmstrip with Gliding Playhead
# ---------------------------------------------------------------------------
def _draw_mini_thumb(
    canvas: Image.Image,
    box: tuple[float, float, float, float],
    idx: int,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    active: bool,
) -> None:
    """Draw a minimal crisp UI wireframe inside a storyboard card thumbnail."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 50 or h < 36:
        return
    d = ImageDraw.Draw(canvas)
    s = fonts.scale
    pad = max(8, int(round(18 * s)))
    accent = theme.accent_primary if active else theme.text_muted
    bar_c = theme.text_secondary if active else theme.card_border

    if idx == 0:
        d.text((x0 + pad, y0 + h * 0.34), _fit_chars(d, script.repo_name, fonts.label, int(w - pad * 2)), font=fonts.label, fill=theme.text_primary if active else theme.text_secondary)
        d.rectangle((x0 + pad, y0 + h * 0.60, x0 + w * 0.62, y0 + h * 0.60 + max(2, int(round(4 * s)))), fill=accent)
    elif idx == 1:
        for r in range(3):
            ry = y0 + h * (0.28 + r * 0.22)
            d.rectangle((x0 + pad, ry, x0 + pad + max(8, int(w * 0.16)), ry + max(3, int(round(5 * s)))), fill=accent if r == 0 else bar_c)
            d.rectangle((x0 + pad + int(w * 0.22), ry, x1 - pad, ry + max(3, int(round(5 * s)))), fill=bar_c)
    elif idx == 2:
        col_w = (w - pad * 3) / 2.0
        _draw_aa_rect(canvas, (x0 + pad, y0 + h * 0.24, x0 + pad + col_w, y0 + h * 0.78), 4, fill=theme.raised_bg, outline=theme.card_border, outline_w=1)
        _draw_aa_rect(canvas, (x0 + pad * 2 + col_w, y0 + h * 0.24, x1 - pad, y0 + h * 0.78), 4, fill=theme.raised_bg, outline=accent if active else theme.card_border, outline_w=1)
    else:
        cmd = f"$ {script.run_cmd.split()[0] if script.run_cmd else script.repo_name}"
        d.text((x0 + pad, y0 + h * 0.32), _fit_chars(d, cmd, fonts.mono_tiny, int(w - pad * 2)), font=fonts.mono_tiny, fill=theme.accent_secondary if active else theme.text_secondary)
        d.rectangle((x0 + pad, y0 + h * 0.60, x0 + w * 0.72, y0 + h * 0.60 + max(3, int(round(5 * s)))), fill=theme.accent_secondary if active else bar_c)


def _render_storyboard_scene(
    canvas: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
    total_sec: float,
) -> None:
    w, h = canvas.size
    s = fonts.scale
    is_wide = w > h
    margin_x = max(18, int(round(112 * s))) if is_wide else max(16, int(round(64 * s)))
    top_y = max(18, int(round(82 * s))) if is_wide else max(18, int(round(68 * s)))

    after_hdr = _draw_scene_header(
        canvas,
        "Core capabilities",
        f"{total_sec:.1f}s total duration",
        margin_x,
        top_y,
        theme,
        fonts,
        scene_t / 0.22,
    )

    items = script.storyboard_items[:4]
    while len(items) < 4:
        items.append((f"0{len(items) + 1} Module", "Built-in component", "core"))

    track_x0, track_x1 = margin_x, w - margin_x
    track_w = track_x1 - track_x0
    track_h = max(120, int(round((340 if is_wide else 680) * s)))
    track_y0 = after_hdr + max(24, int(round(92 * s)))
    track_y1 = min(h - max(80, int(round(200 * s))), track_y0 + track_h)

    _draw_aa_rect(canvas, (track_x0, track_y0, track_x1, track_y1), max(8, int(round(14 * s))), fill=theme.card_bg, outline=theme.card_border, outline_w=1)

    pad = max(10, int(round(22 * s)))
    # Smooth playhead sweep from 0.0 -> 1.0 across cards
    sweep = ease_in_out_cubic(max(0.0, min(1.0, (scene_t - 0.08) / 0.80)))
    active_idx = min(3, int(sweep * 4.0))

    if is_wide:
        gap = max(8, int(round(16 * s)))
        cw = (track_w - pad * 2 - gap * 3) / 4.0
        ch = track_y1 - track_y0 - pad * 2
        for idx, (label, caption, meta) in enumerate(items):
            cx0 = track_x0 + pad + idx * (cw + gap)
            cx1 = cx0 + cw
            cy0, cy1 = track_y0 + pad, track_y1 - pad
            is_act = idx == active_idx
            _draw_aa_rect(
                canvas,
                (cx0, cy0, cx1, cy1),
                max(6, int(round(10 * s))),
                fill=theme.terminal_bg,
                outline=theme.accent_primary if is_act else theme.card_border,
                outline_w=2 if is_act else 1,
            )
            _draw_mini_thumb(canvas, (cx0, cy0, cx1, cy1 - int(round(56 * s))), idx, script, theme, fonts, is_act)
            d = ImageDraw.Draw(canvas)
            l_fg = theme.text_primary if is_act else theme.text_secondary
            d.text((cx0 + max(8, int(round(14 * s))), cy1 - int(round(54 * s))), _fit_chars(d, label, fonts.mono_tiny, int(cw - 20)), font=fonts.mono_tiny, fill=l_fg)
            d.text((cx0 + max(8, int(round(14 * s))), cy1 - int(round(30 * s))), _fit_chars(d, caption, fonts.mono_tiny, int(cw - 20)), font=fonts.mono_tiny, fill=theme.text_muted)

        # Floating playhead timecode pill + edge tick (stops at card border so it never slices text)
        ph_x = track_x0 + pad + sweep * (track_w - pad * 2)
        d = ImageDraw.Draw(canvas)
        tick_top = track_y0 - max(10, int(round(16 * s)))
        d.line((ph_x, tick_top, ph_x, track_y0 + pad), fill=theme.accent_primary, width=max(2, int(round(3 * s))))
        d.line((ph_x, track_y1 - pad, ph_x, track_y1 + max(10, int(round(16 * s)))), fill=theme.accent_primary, width=max(2, int(round(3 * s))))
        pill_w = max(44, int(round(78 * s)))
        pill_h = max(18, int(round(30 * s)))
        px0 = max(track_x0, min(track_x1 - pill_w, ph_x - pill_w / 2.0))
        py0 = tick_top - pill_h
        _draw_aa_rect(canvas, (px0, py0, px0 + pill_w, py0 + pill_h), pill_h // 2, fill=theme.accent_primary)
        _draw_centered_text(ImageDraw.Draw(canvas), (px0, py0, px0 + pill_w, py0 + pill_h), _format_mmss(sweep * total_sec), fonts.mono_tiny, (10, 12, 16))
    else:
        # 2x2 grid for square/vertical formats
        gap = max(10, int(round(18 * s)))
        cw = (track_w - pad * 2 - gap) / 2.0
        ch = (track_y1 - track_y0 - pad * 2 - gap) / 2.0
        for idx, (label, caption, meta) in enumerate(items):
            col, row = idx % 2, idx // 2
            cx0 = track_x0 + pad + col * (cw + gap)
            cy0 = track_y0 + pad + row * (ch + gap)
            is_act = idx == active_idx
            _draw_aa_rect(
                canvas,
                (cx0, cy0, cx0 + cw, cy0 + ch),
                max(6, int(round(10 * s))),
                fill=theme.terminal_bg,
                outline=theme.accent_primary if is_act else theme.card_border,
                outline_w=2 if is_act else 1,
            )
            _draw_mini_thumb(canvas, (cx0, cy0, cx0 + cw, cy0 + ch - int(round(52 * s))), idx, script, theme, fonts, is_act)
            d = ImageDraw.Draw(canvas)
            d.text((cx0 + 14, cy0 + ch - int(round(48 * s))), _fit_chars(d, label, fonts.mono_tiny, int(cw - 24)), font=fonts.mono_tiny, fill=theme.text_primary if is_act else theme.text_secondary)
            d.text((cx0 + 14, cy0 + ch - int(round(26 * s))), _fit_chars(d, caption, fonts.mono_tiny, int(cw - 24)), font=fonts.mono_tiny, fill=theme.text_muted)

    # Ruler ticks below track
    ruler_y = track_y1 + max(12, int(round(22 * s)))
    d = ImageDraw.Draw(canvas)
    ticks = 20
    for i in range(ticks + 1):
        tx = track_x0 + (track_w * i) / ticks
        th = max(6, int(round((16 if i % 5 == 0 else 8) * s)))
        d.line((tx, ruler_y, tx, ruler_y + th), fill=theme.card_border, width=1)
        if i % 5 == 0:
            lbl = _format_mmss((total_sec * i) / ticks)
            lw = d.textlength(lbl, font=fonts.mono_tiny)
            lx = max(track_x0, min(track_x1 - lw, tx - lw / 2.0))
            d.text((lx, ruler_y + th + max(4, int(round(8 * s)))), lbl, font=fonts.mono_tiny, fill=theme.text_muted)

    # Bottom note row + bordered repo URL pill
    note_y = ruler_y + max(34, int(round(84 * s)))
    if note_y < h - max(60, int(round(108 * s))):
        note_txt = f"Generated directly from {script.full_name} metadata and README"
        d.text((margin_x, note_y), _fit_chars(d, note_txt, fonts.subtitle, int(track_w * 0.72)), font=fonts.subtitle, fill=theme.text_secondary)
        pill_label = script.repo_url if len(script.repo_url) <= 34 else script.repo_name
        pw = d.textlength(pill_label, font=fonts.mono_tiny) + max(14, int(round(28 * s)))
        _draw_chip(canvas, track_x1 - pw, note_y - 2, pill_label, theme, fonts, font=fonts.mono_tiny)


# ---------------------------------------------------------------------------
# Scene 4: Showcase (Elevated Card + 3-Tab Segmented Switcher)
# ---------------------------------------------------------------------------
def _render_showcase_scene(
    canvas: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> None:
    w, h = canvas.size
    s = fonts.scale
    is_wide = w > h
    margin_x = max(18, int(round(112 * s))) if is_wide else max(16, int(round(64 * s)))
    top_y = max(18, int(round(82 * s))) if is_wide else max(18, int(round(68 * s)))

    tabs = script.showcase_tabs[:3]
    while len(tabs) < 3:
        tabs.append(("Details", "Repository overview", [script.repo_url]))

    tab_hint = "  ·  ".join(t[0] for t in tabs)
    after_hdr = _draw_scene_header(
        canvas,
        f"Explore {script.repo_name}",
        tab_hint,
        margin_x,
        top_y,
        theme,
        fonts,
        scene_t / 0.22,
    )

    if scene_t < 0.34:
        active_tab = 0
        slide_pos = 0.0
    elif scene_t < 0.67:
        active_tab = 1
        slide_pos = ease_out_quart(min(1.0, (scene_t - 0.34) / 0.10))
    else:
        active_tab = 2
        slide_pos = 1.0 + ease_out_quart(min(1.0, (scene_t - 0.67) / 0.10))

    # Centered elevated showcase card (sized snugly to eliminate dead space)
    card_w = min(int(round(1180 * s)), w - margin_x * 2) if is_wide else (w - margin_x * 2)
    card_h = max(150, int(round((380 if is_wide else 470) * s)))
    card_x0 = (w - card_w) // 2
    seg_h = max(26, int(round(50 * s)))
    total_stack_h = card_h + max(18, int(round(36 * s))) + seg_h
    avail_top = after_hdr + max(20, int(round(48 * s)))
    avail_bot = h - max(38, int(round(88 * s)))
    card_y0 = max(avail_top, int(avail_top + (avail_bot - avail_top - total_stack_h) * 0.42))
    card_y1 = min(avail_bot - seg_h - max(16, int(round(28 * s))), card_y0 + card_h)
    rad = max(10, int(round(16 * s)))

    _draw_aa_rect(canvas, (card_x0, card_y0, card_x0 + card_w, card_y1), rad, fill=theme.card_bg, outline=theme.card_border, outline_w=1)
    pad = max(16, int(round(36 * s)))
    tab_name, tab_sub, tab_lines = tabs[active_tab]
    d = ImageDraw.Draw(canvas)

    # Card header row
    d.text((card_x0 + pad, card_y0 + pad * 0.8), script.full_name, font=fonts.mono_tiny, fill=theme.text_muted)
    chip_w = d.textlength(tab_name, font=fonts.mono_tiny) + max(14, int(round(24 * s)))
    _draw_chip(
        canvas,
        card_x0 + card_w - pad - chip_w,
        card_y0 + pad * 0.62,
        tab_name,
        theme,
        fonts,
        height_px=max(18, int(round(30 * s))),
        border=theme.accent_primary,
        fg=theme.text_primary,
        font=fonts.mono_tiny,
    )

    title_y = card_y0 + pad * 0.8 + _line_height(d, fonts.mono_tiny, 1.8)
    d.text((card_x0 + pad, title_y), tab_sub, font=fonts.card_title, fill=theme.text_primary)

    # Inner dark content well with balanced vertical padding & line numbers
    well_y0 = title_y + _line_height(d, fonts.card_title, 1.55)
    well_y1 = card_y1 - pad * 0.85
    well_box = (card_x0 + pad, well_y0, card_x0 + card_w - pad, well_y1)
    if well_y1 - well_y0 >= 60:
        _draw_aa_rect(canvas, well_box, max(6, int(round(10 * s))), fill=theme.terminal_bg, outline=theme.card_border, outline_w=1)
        wd = ImageDraw.Draw(canvas)
        wpad = max(12, int(round(24 * s)))
        visible = [_safe_glyphs(ln) for ln in tab_lines[:6]]
        inner_h = (well_box[3] - well_box[1]) - wpad * 2
        row_step = max(_line_height(wd, fonts.mono_small, 1.45), inner_h / max(1, len(visible)))
        row_step = min(row_step, _line_height(wd, fonts.mono_small, 2.05))
        block_h = row_step * len(visible)
        start_y = well_box[1] + ((well_box[3] - well_box[1]) - block_h) / 2.0
        avail_w = int(well_box[2] - well_box[0] - wpad * 2)
        for i, line in enumerate(visible):
            ly = start_y + i * row_step
            if i > 0:
                wd.line((well_box[0] + wpad, ly - row_step * 0.14, well_box[2] - wpad, ly - row_step * 0.14), fill=lerp_color(theme.terminal_bg, theme.card_border, 0.55), width=1)
            stripped = line.strip()
            if stripped.startswith("$"):
                fg = theme.terminal_text
            elif stripped.startswith(("Installed", "Ready")):
                fg = theme.terminal_green
            elif stripped.startswith(("def ", "class ", "from ", "import ", "const ", "function ")):
                fg = theme.accent_primary
            else:
                fg = theme.text_secondary
            _draw_centered_text(
                wd,
                (well_box[0] + wpad, ly, well_box[2] - wpad, ly + row_step * 0.85),
                _fit_chars(wd, line, fonts.mono_small, avail_w),
                fonts.mono_small,
                fg,
                align="left",
            )

    # Segmented 3-option switcher pill below card
    seg_y0 = card_y1 + max(16, int(round(34 * s)))
    if seg_y0 + seg_h < h - max(36, int(round(76 * s))):
        seg_w = min(int(round(520 * s)), card_w)
        seg_x0 = (w - seg_w) // 2
        _draw_aa_rect(canvas, (seg_x0, seg_y0, seg_x0 + seg_w, seg_y0 + seg_h), max(6, int(round(10 * s))), fill=theme.card_bg, outline=theme.card_border, outline_w=1)
        item_w = (seg_w - 8) / 3.0
        act_x0 = seg_x0 + 4 + slide_pos * item_w
        _draw_aa_rect(canvas, (act_x0, seg_y0 + 4, act_x0 + item_w, seg_y0 + seg_h - 4), max(4, int(round(7 * s))), fill=theme.raised_bg, outline=theme.accent_primary, outline_w=1)
        sd = ImageDraw.Draw(canvas)
        for idx, (tn, _, _) in enumerate(tabs):
            tx0 = seg_x0 + 4 + idx * item_w
            fg = theme.text_primary if idx == active_tab else theme.text_muted
            _draw_centered_text(sd, (tx0, seg_y0, tx0 + item_w, seg_y0 + seg_h), tn, fonts.mono_tiny, fg)


# ---------------------------------------------------------------------------
# Scene 5: Architecture (Animated Format Frame or Language/Layout Map + 3 Specs)
# ---------------------------------------------------------------------------
def _is_multi_aspect_repo(script: PromoScript) -> bool:
    blob = " ".join([script.repo_name, script.tagline, script.hook] + [t + " " + d for t, d in script.features]).lower()
    return "16:9" in blob and "9:16" in blob


def _render_architecture_scene(
    canvas: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> None:
    w, h = canvas.size
    s = fonts.scale
    is_wide = w > h
    margin_x = max(18, int(round(112 * s))) if is_wide else max(16, int(round(64 * s)))
    top_y = max(18, int(round(82 * s))) if is_wide else max(18, int(round(68 * s)))
    footer_h = max(22, int(round(60 * s)))
    usable_h = h - footer_h

    multi_aspect = _is_multi_aspect_repo(script)
    hdr_title = "Every social aspect ratio" if multi_aspect else "Architecture and stack"
    hdr_right = "16:9  ·  1:1  ·  9:16" if multi_aspect else "  ·  ".join(list(script.languages.keys())[:3] or [script.stats.get("language", "Code")])
    after_hdr = _draw_scene_header(canvas, hdr_title, hdr_right, margin_x, top_y, theme, fonts, scene_t / 0.22)

    body_top = after_hdr + max(18, int(round(48 * s)))
    body_bottom = usable_h - max(24, int(round(64 * s)))

    if is_wide:
        gap_x = max(18, int(round(48 * s)))
        left_w = int((w - margin_x * 2 - gap_x) * 0.48)
        left_box = (margin_x, body_top, margin_x + left_w, body_bottom)
        right_x0, right_x1 = margin_x + left_w + gap_x, w - margin_x
        right_top, right_bottom = body_top, body_bottom
    else:
        total_h = body_bottom - body_top
        left_box = (margin_x, body_top, w - margin_x, body_top + int(total_h * 0.48))
        right_x0, right_x1 = margin_x, w - margin_x
        right_top = left_box[3] + max(16, int(round(28 * s)))
        right_bottom = body_bottom

    # Left framed visual card
    _draw_aa_rect(canvas, left_box, max(10, int(round(16 * s))), fill=theme.card_bg, outline=theme.card_border, outline_w=1)
    if multi_aspect:
        lx0, ly0, lx1, ly1 = left_box
        lw, lh = lx1 - lx0, ly1 - ly0
        cx, cy = (lx0 + lx1) / 2.0, ly0 + lh * 0.44
        if scene_t < 0.34:
            idx, rw, rh, label, sub = 0, lw * 0.66, lw * 0.66 * 9 / 16, "16:9", "1920 × 1080 · YouTube · README"
        elif scene_t < 0.67:
            idx, rw, rh, label, sub = 1, min(lw * 0.44, lh * 0.56), min(lw * 0.44, lh * 0.56), "1:1", "1080 × 1080 · LinkedIn feed"
        else:
            idx, rw, rh, label, sub = 2, lh * 0.60 * 9 / 16, lh * 0.60, "9:16", "1080 × 1920 · Shorts · Reels"
        f_box = (cx - rw / 2.0, cy - rh / 2.0, cx + rw / 2.0, cy + rh / 2.0)
        _draw_aa_rect(canvas, f_box, max(6, int(round(10 * s))), fill=theme.terminal_bg, outline=theme.accent_primary, outline_w=2)
        d = ImageDraw.Draw(canvas)
        lf = load_font(max(12, int(round(46 * s))), display=not fonts.use_serif, serif=fonts.use_serif)
        _draw_centered_text(d, (f_box[0], f_box[1], f_box[2], cy + 2), label, lf, theme.text_primary)
        _draw_centered_text(d, (f_box[0], cy + max(6, int(round(14 * s))), f_box[2], f_box[3]), sub, fonts.mono_tiny, theme.text_secondary)

        # Mini selector pills inside left card
        seg_w = min(int(round(270 * s)), lw * 0.65)
        seg_h = max(20, int(round(36 * s)))
        sx0 = cx - seg_w / 2.0
        sy0 = ly1 - seg_h - max(14, int(round(32 * s)))
        _draw_aa_rect(canvas, (sx0, sy0, sx0 + seg_w, sy0 + seg_h), max(5, int(round(8 * s))), fill=theme.terminal_bg, outline=theme.card_border, outline_w=1)
        iw = seg_w / 3.0
        _draw_aa_rect(canvas, (sx0 + 3 + idx * iw, sy0 + 3, sx0 + (idx + 1) * iw - 3, sy0 + seg_h - 3), max(3, int(round(5 * s))), fill=theme.raised_bg, outline=theme.accent_primary, outline_w=1)
        sd = ImageDraw.Draw(canvas)
        for bi, bl in enumerate(("16:9", "1:1", "9:16")):
            _draw_centered_text(sd, (sx0 + bi * iw, sy0, sx0 + (bi + 1) * iw, sy0 + seg_h), bl, fonts.mono_tiny, theme.text_primary if bi == idx else theme.text_muted)
    else:
        # Language breakdown bar + clean repository directory tree
        lx0, ly0, lx1, ly1 = left_box
        pad = max(14, int(round(36 * s)))
        d = ImageDraw.Draw(canvas)
        d.text((lx0 + pad, ly0 + pad), "Language breakdown", font=fonts.mono_tiny, fill=theme.text_muted)
        langs = list(script.languages.items())[:4] or [(script.stats.get("language", "Code"), 100.0)]
        bar_y = ly0 + pad + _line_height(d, fonts.mono_tiny, 2.2)
        bar_h = max(8, int(round(12 * s)))
        bar_w = int(lx1 - lx0 - pad * 2)
        bar_colors = (theme.accent_primary, theme.accent_secondary, theme.text_secondary, theme.text_muted)
        _draw_aa_rect(canvas, (lx0 + pad, bar_y, lx0 + pad + bar_w, bar_y + bar_h), bar_h // 2, fill=theme.terminal_bg)
        cur_x = float(lx0 + pad)
        anim_w = ease_out_quart(min(1.0, scene_t / 0.35))
        for i, (lname, pct) in enumerate(langs):
            seg = max(6.0, (bar_w * (pct / 100.0)) * anim_w)
            seg_end = min(lx0 + pad + bar_w, cur_x + seg)
            if seg_end > cur_x + 2:
                _draw_aa_rect(canvas, (cur_x, bar_y, seg_end, bar_y + bar_h), bar_h // 2, fill=bar_colors[i % len(bar_colors)])
            cur_x = seg_end

        # Legend row with optically centered dots
        leg_y = bar_y + bar_h + max(10, int(round(20 * s)))
        leg_x = float(lx0 + pad)
        d = ImageDraw.Draw(canvas)
        leg_lh = _line_height(d, fonts.mono_tiny, 1.2)
        dot_sz = max(6, int(round(8 * s)))
        for i, (lname, pct) in enumerate(langs[:3]):
            lbl = f"{lname} {pct:.0f}%"
            dot_cy = leg_y + leg_lh * 0.42
            d.ellipse((leg_x, dot_cy - dot_sz / 2.0, leg_x + dot_sz, dot_cy + dot_sz / 2.0), fill=bar_colors[i % len(bar_colors)])
            d.text((leg_x + dot_sz + max(6, int(round(10 * s))), leg_y), lbl, font=fonts.mono_tiny, fill=theme.text_secondary)
            leg_x += d.textlength(lbl, font=fonts.mono_tiny) + dot_sz + max(22, int(round(36 * s)))

        # File tree distributed cleanly across remaining height
        tree_hdr_y = leg_y + leg_lh + max(18, int(round(38 * s)))
        d.text((lx0 + pad, tree_hdr_y), "Project structure", font=fonts.mono_tiny, fill=theme.text_muted)
        tree_top = tree_hdr_y + _line_height(d, fonts.mono_tiny, 1.9)
        tree_bot = ly1 - pad
        files = script.repo_files[:7] or ["README.md", "src/", "tests/"]
        avail_tree_h = max(60.0, tree_bot - tree_top)
        row_h = min(max(_line_height(d, fonts.mono_small, 1.55), avail_tree_h / max(1, len(files))), max(34, int(round(58 * s))))
        active_row = min(len(files) - 1, int(max(0.0, scene_t - 0.12) * len(files) * 1.1))
        for i, fp in enumerate(files):
            ry = tree_top + i * row_h
            if ry + row_h * 0.85 > tree_bot:
                break
            is_act = i == active_row
            is_dir = fp.endswith("/")
            if is_act:
                _draw_aa_rect(canvas, (lx0 + pad - 6, ry, lx1 - pad + 6, ry + row_h - 4), 6, fill=theme.raised_bg, outline=theme.card_border, outline_w=1)
            dd = ImageDraw.Draw(canvas)
            kind = "dir" if is_dir else "file"
            color = theme.accent_primary if (is_dir and is_act) else (theme.text_primary if is_act else theme.text_secondary)
            _draw_centered_text(dd, (lx0 + pad + 10, ry, lx1 - pad - 60, ry + row_h - 4), fp, fonts.mono_small, color, align="left")
            _draw_centered_text(dd, (lx1 - pad - 70, ry, lx1 - pad - 8, ry + row_h - 4), kind, fonts.mono_tiny, theme.text_muted, align="right")

    # Right: 3 stacked quiet spec cards
    specs = script.spec_cards[:3]
    while len(specs) < 3:
        specs.append(("Ready", "v1", "Built for clean developer workflows."))
    gap_y = max(10, int(round(18 * s)))
    card_h = max(60, (right_bottom - right_top - gap_y * 2) / 3.0)
    for idx, (st, badge, desc) in enumerate(specs):
        cy0 = right_top + idx * (card_h + gap_y)
        cy1 = cy0 + card_h
        reveal = ease_out_quart(max(0.0, min(1.0, (scene_t - 0.08 - idx * 0.10) / 0.24)))
        if reveal <= 0.04:
            continue
        _draw_aa_rect(canvas, (right_x0, cy0, right_x1, cy1), max(8, int(round(12 * s))), fill=theme.card_bg, outline=theme.card_border, outline_w=1)
        d = ImageDraw.Draw(canvas)
        cpad = max(14, int(round(28 * s)))
        d.text((right_x0 + cpad, cy0 + card_h * 0.22), _fit_chars(d, st, fonts.card_title, int((right_x1 - right_x0) * 0.62)), font=fonts.card_title, fill=theme.text_primary)
        if badge:
            bw = d.textlength(badge, font=fonts.mono_tiny)
            d.text((right_x1 - cpad - bw, cy0 + card_h * 0.26), badge, font=fonts.mono_tiny, fill=theme.accent_primary if idx == 0 else theme.text_muted)
        desc_lines = _wrap_text(d, desc, fonts.body, int(right_x1 - right_x0 - cpad * 2), max_lines=2)
        dlh = _line_height(d, fonts.body, 1.32)
        dy = cy0 + card_h * 0.52
        for li, dl in enumerate(desc_lines):
            if dy + (li + 1) * dlh <= cy1 - cpad * 0.25:
                d.text((right_x0 + cpad, dy + li * dlh), dl, font=fonts.body, fill=theme.text_secondary)


# ---------------------------------------------------------------------------
# Scene 6: Outro / Get Started Lockup
# ---------------------------------------------------------------------------
def _render_outro_scene(
    canvas: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> None:
    w, h = canvas.size
    s = fonts.scale
    footer_h = max(22, int(round(60 * s)))
    usable_h = h - footer_h
    d = ImageDraw.Draw(canvas)

    center_y = usable_h * (0.44 if theme.locked_horizon else 0.46)
    e1 = ease_out_quart(min(1.0, scene_t / 0.24))
    e2 = ease_out_quart(max(0.0, min(1.0, (scene_t - 0.10) / 0.24)))
    e3 = ease_out_quart(max(0.0, min(1.0, (scene_t - 0.18) / 0.24)))

    # Centered repo mark
    mark_size = max(24, int(round(64 * s)))
    if e1 > 0.04:
        _draw_repo_mark(canvas, (w - mark_size) // 2, int(center_y - mark_size * 2.55), mark_size, script, theme, fonts)

    # Repo title + quiet version
    title_font = _fit_font(d, script.repo_name, int(w * 0.78), max(16, int(round(68 * s))), min_size=14, display=not fonts.use_serif, serif=fonts.use_serif)
    tw = d.textlength(script.repo_name, font=title_font)
    title_y = center_y - mark_size * 1.25
    _draw_clipped_text(canvas, ((w - tw) / 2.0, title_y), script.repo_name, title_font, theme.text_primary, e1)

    tlh = _line_height(d, title_font, 1.32)
    closing = script.headline or f"Explore {script.repo_name} on GitHub"
    sub_f = _fit_font(d, closing, int(w * 0.78), max(10, int(round(26 * s))), min_size=10)
    sw = d.textlength(closing, font=sub_f)
    sub_y = title_y + tlh
    _draw_clipped_text(canvas, ((w - sw) / 2.0, sub_y), closing, sub_f, theme.text_secondary, e2)

    # Full-width centered install command bar (never truncates, generous gap below subtitle!)
    if e2 > 0.05:
        bar_w = min(int(round(920 * s)), int(w * 0.86))
        bar_h = max(34, int(round(78 * s)))
        bx0 = (w - bar_w) / 2.0
        by0 = sub_y + _line_height(d, sub_f, 1.8) + max(18, int(round(36 * s)))
        type_p = max(0.0, min(1.0, (scene_t - 0.14) / 0.34))
        blink = int(scene_t * 9.0) % 2 == 0
        _draw_cmd_box(
            canvas,
            (bx0, by0, bx0 + bar_w, by0 + bar_h),
            script.install_cmd,
            theme,
            fonts,
            progress=type_p,
            show_cursor=(type_p < 1.0 or blink),
            base_mono_size=max(10, int(round(21 * s))),
        )

        # URL line
        url_y = by0 + bar_h + max(14, int(round(32 * s)))
        uw = d.textlength(script.repo_url, font=fonts.mono_small)
        _draw_clipped_text(canvas, ((w - uw) / 2.0, url_y), script.repo_url, fonts.mono_small, theme.text_secondary, e3)

        # Centered 3 meta chips
        if e3 > 0.05:
            chip_y = url_y + _line_height(d, fonts.mono_small, 1.95)
            gap = max(6, int(round(12 * s)))
            chips = script.meta_chips[:3]
            widths = [d.textlength(c, font=fonts.mono_small) + max(16, int(round(28 * s))) for c in chips]
            total_cw = sum(widths) + gap * max(0, len(chips) - 1)
            cx = (w - total_cw) / 2.0
            for c in chips:
                cw = _draw_chip(canvas, cx, chip_y, c, theme, fonts)
                cx += cw + gap


def _render_scene_frame(
    bg_base: Image.Image,
    scene_name: str,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
    total_sec: float,
) -> Image.Image:
    frame = bg_base.copy()
    _draw_horizon_datum(frame, theme)
    if scene_name == "hero":
        _render_hero_scene(frame, script, theme, fonts, scene_t)
    elif scene_name == "pipeline":
        _render_pipeline_scene(frame, script, theme, fonts, scene_t)
    elif scene_name == "storyboard":
        _render_storyboard_scene(frame, script, theme, fonts, scene_t, total_sec)
    elif scene_name == "showcase":
        _render_showcase_scene(frame, script, theme, fonts, scene_t)
    elif scene_name == "architecture":
        _render_architecture_scene(frame, script, theme, fonts, scene_t)
    else:
        _render_outro_scene(frame, script, theme, fonts, scene_t)
    return frame


def _shift_frame_y(frame: Image.Image, dy: int, bg_color: RGB) -> Image.Image:
    if dy == 0:
        return frame
    shifted = Image.new("RGB", frame.size, bg_color)
    shifted.paste(frame, (0, dy))
    return shifted


def _sanitize_stem(raw: str) -> str:
    name = Path(raw).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip(".-")
    return cleaned or "promo"


def _export_gif_ffmpeg(
    mp4_path: Path,
    gif_path: Path,
    gif_width: int,
    gif_fps: int,
    max_colors: int = 112,
) -> bool:
    """Export a crisp, compact GitHub-ready GIF via 2-pass FFmpeg palettegen/paletteuse."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        palette_path = Path(tmp.name)
    try:
        vf_scale = f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos"
        p1 = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(mp4_path),
                "-vf",
                f"{vf_scale},palettegen=max_colors={max_colors}:stats_mode=diff",
                str(palette_path),
            ],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        if p1.returncode != 0 or not palette_path.is_file():
            return False
        p2 = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(mp4_path),
                "-i",
                str(palette_path),
                "-lavfi",
                f"{vf_scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
                "-loop",
                "0",
                str(gif_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        return p2.returncode == 0 and gif_path.is_file() and gif_path.stat().st_size > 1000
    except Exception:
        return False
    finally:
        try:
            palette_path.unlink(missing_ok=True)
        except OSError:
            pass


def render_promo(
    script: PromoScript,
    config: RenderConfig,
    progress_cb: Callable[[int, int], None] | None = None,
) -> RenderResult:
    """Render a voiced 1080p social MP4 and/or optimized GitHub README GIF."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    stem = _sanitize_stem(config.file_stem or f"{script.repo_name}-promo")
    mp4_path = config.output_dir / f"{stem}.mp4" if config.output_format in ("both", "mp4") else None
    gif_path = config.output_dir / f"{stem}.gif" if config.output_format in ("both", "gif") else None

    # 1. Optional neural voiceover synthesis (skipped cleanly when disabled or tiny smoke test)
    voice_clips: list[np.ndarray] | None = None
    voiced = False
    want_audio = bool(config.enable_audio and mp4_path is not None and config.width >= 320)
    resolved_voice = resolve_voice(config.voice) if want_audio else None
    if resolved_voice and script.narration:
        voice_clips = synthesize_scene_voices(script.narration[: len(SCENE_DURATIONS)], resolved_voice)
        voiced = voice_clips is not None and any(c.size > 0 for c in voice_clips)

    scene_durations = compute_scene_durations(voice_clips, SCENE_DURATIONS)
    total_sec = sum(sec for _, sec in scene_durations)

    theme = get_theme(config.theme)
    bg_base = _draw_bg(config.width, config.height, theme)
    fonts = _build_fonts(config.width, config.height, theme)

    scene_frames: list[tuple[str, int, float]] = [
        (name, max(1, int(round(sec * config.fps))), sec) for name, sec in scene_durations
    ]
    total_frames = sum(count for _, count, _ in scene_frames)

    # Write frames to requested MP4 (or temp MP4 solely for crisp FFmpeg GIF conversion)
    temp_mp4_path: Path | None = None
    encode_mp4_path = mp4_path
    if encode_mp4_path is None and gif_path is not None:
        temp_mp4_path = config.output_dir / f".{stem}.gifsrc.mp4"
        encode_mp4_path = temp_mp4_path

    mp4_writer = None
    if encode_mp4_path is not None:
        mp4_writer = imageio.get_writer(
            str(encode_mp4_path),
            fps=config.fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=8,
            quality=8,
            ffmpeg_log_level="error",
        )

    trans_frames = max(1, int(round(0.28 * config.fps)))
    shift_px = max(3, min(14, int(round(12 * fonts.scale))))
    frame_idx = 0
    prev_end_frame: Image.Image | None = None
    fallback_gif_frames: list[Image.Image] = []
    use_fallback_gif = False

    try:
        for scene_idx, (scene_name, count, _dur) in enumerate(scene_frames):
            fade_len = min(trans_frames, max(1, count // 3)) if scene_idx > 0 else 0
            last_scene_frame: Image.Image | None = None

            for local_idx in range(count):
                scene_t = local_idx / max(1, count - 1) if count > 1 else 1.0
                elapsed_sec = frame_idx / max(1.0, float(config.fps))

                curr_frame = _render_scene_frame(bg_base, scene_name, script, theme, fonts, scene_t, total_sec)
                last_scene_frame = curr_frame

                if prev_end_frame is not None and local_idx < fade_len:
                    blend_alpha = ease_in_out_cubic((local_idx + 1) / (fade_len + 1))
                    out_dy = -int(round(shift_px * blend_alpha))
                    in_dy = int(round(shift_px * (1.0 - blend_alpha)))
                    composed = Image.blend(
                        _shift_frame_y(prev_end_frame, out_dy, theme.bg_top),
                        _shift_frame_y(curr_frame, in_dy, theme.bg_top),
                        blend_alpha,
                    )
                else:
                    composed = curr_frame

                if theme.film_grain > 0.0:
                    composed = _apply_film_grain(composed, theme.film_grain)

                _draw_cinema_footer(composed, scene_name, elapsed_sec, total_sec, theme, fonts)

                if mp4_writer is not None:
                    mp4_writer.append_data(np.asarray(composed))

                frame_idx += 1
                if progress_cb is not None:
                    progress_cb(frame_idx, total_frames)

            prev_end_frame = last_scene_frame
    finally:
        if mp4_writer is not None:
            mp4_writer.close()

    # 2. Export crisp 2-pass GitHub GIF BEFORE film grain bloat or audio muxing
    if gif_path is not None and encode_mp4_path is not None and encode_mp4_path.is_file():
        eff_gif_fps = config.gif_fps if total_sec <= 32.0 else min(config.gif_fps, 10)
        ok = _export_gif_ffmpeg(
            encode_mp4_path,
            gif_path,
            gif_width=config.gif_width,
            gif_fps=eff_gif_fps,
            max_colors=96 if theme.film_grain > 0 else 112,
        )
        if not ok:
            use_fallback_gif = True

    if use_fallback_gif and gif_path is not None:
        gif_h = max(2, int(round(config.height * (config.gif_width / config.width))))
        for scene_idx, (scene_name, _count, _dur) in enumerate(scene_frames):
            img = _render_scene_frame(bg_base, scene_name, script, theme, fonts, 0.85, total_sec)
            _draw_cinema_footer(img, scene_name, (scene_idx + 1) * (total_sec / len(scene_frames)), total_sec, theme, fonts)
            small = img.resize((config.gif_width, gif_h), Image.Resampling.LANCZOS)
            fallback_gif_frames.append(small.quantize(colors=96, method=Image.Quantize.FASTOCTREE))
        if fallback_gif_frames:
            fallback_gif_frames[0].save(
                str(gif_path),
                save_all=True,
                append_images=fallback_gif_frames[1:],
                duration=900,
                loop=0,
                optimize=True,
            )

    if temp_mp4_path is not None:
        try:
            temp_mp4_path.unlink(missing_ok=True)
        except OSError:
            pass

    # 3. Mix voiceover + studio SFX bed and mux AAC into final social MP4
    if want_audio and mp4_path is not None and mp4_path.is_file():
        audio_pcm = mix_studio_audio(scene_durations, voice_clips=voice_clips)
        mux_audio_into_mp4(mp4_path, audio_pcm)

    return RenderResult(
        mp4_path=mp4_path,
        gif_path=gif_path,
        total_frames=total_frames,
        duration_sec=total_frames / max(1, config.fps),
        voiced=voiced,
    )
