"""Pillow + NumPy frame renderer and MP4/GIF exporter for repo-to-promo."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .models import PromoScript, RenderConfig
from .themes import ThemePalette, get_theme, load_font

SCENE_DURATIONS: tuple[tuple[str, float], ...] = (
    ("hero", 3.5),
    ("hook", 3.5),
    ("features", 5.0),
    ("terminal", 4.5),
    ("outro", 2.5),
)

_STAR_AMBER = (234, 179, 8)


@dataclass(slots=True)
class RenderResult:
    """Paths and metadata produced by a render run."""

    mp4_path: Path | None
    gif_path: Path | None
    total_frames: int
    duration_sec: float


@dataclass(slots=True)
class _FontSet:
    eyebrow: ImageFont.FreeTypeFont | ImageFont.ImageFont
    section_title: ImageFont.FreeTypeFont | ImageFont.ImageFont
    subtitle: ImageFont.FreeTypeFont | ImageFont.ImageFont
    row_title: ImageFont.FreeTypeFont | ImageFont.ImageFont
    body: ImageFont.FreeTypeFont | ImageFont.ImageFont
    mono: ImageFont.FreeTypeFont | ImageFont.ImageFont
    mono_bold: ImageFont.FreeTypeFont | ImageFont.ImageFont
    mono_small: ImageFont.FreeTypeFont | ImageFont.ImageFont
    button: ImageFont.FreeTypeFont | ImageFont.ImageFont


def ease_out_cubic(t: float) -> float:
    """Smooth deceleration curve clamped to [0, 1]."""
    clamped = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - clamped) ** 3


def ease_out_quart(t: float) -> float:
    """Crisp, composed deceleration curve clamped to [0, 1]."""
    clamped = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - clamped) ** 4


def ease_in_out_cubic(t: float) -> float:
    """Symmetric easing curve for scene cross-dissolves."""
    x = max(0.0, min(1.0, t))
    return 4.0 * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def lerp_color(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    """Linearly interpolate between two RGB colors."""
    clamped = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * clamped),
        int(c1[1] + (c2[1] - c1[1]) * clamped),
        int(c1[2] + (c2[2] - c1[2]) * clamped),
    )


def _step_surface(color: tuple[int, int, int], delta: int) -> tuple[int, int, int]:
    """Shift a neutral surface by a subtle tone step without changing hue."""
    is_light = sum(color) > 380
    offset = -delta if is_light else delta
    return (
        max(0, min(255, color[0] + offset)),
        max(0, min(255, color[1] + offset)),
        max(0, min(255, color[2] + offset)),
    )


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    max_lines: int = 4,
) -> list[str]:
    """Wrap text by pixel width so it never overflows surfaces."""
    words = text.split()
    if not words or max_width <= 20:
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


def _build_background(width: int, height: int, theme: ThemePalette) -> Image.Image:
    """Pre-render quiet neutral canvas once per video."""
    return Image.new("RGB", (width, height), theme.bg_top)


def _build_fonts(width: int, height: int) -> _FontSet:
    base = min(width, height)
    scale = max(0.28, base / 720.0)
    if height > width:
        scale *= 0.88
    return _FontSet(
        eyebrow=load_font(max(10, int(18 * scale)), bold=False, mono=True),
        section_title=load_font(max(14, int(36 * scale)), bold=True),
        subtitle=load_font(max(11, int(23 * scale)), bold=False),
        row_title=load_font(max(11, int(22 * scale)), bold=True),
        body=load_font(max(10, int(18 * scale)), bold=False),
        mono=load_font(max(10, int(18 * scale)), bold=False, mono=True),
        mono_bold=load_font(max(10, int(18 * scale)), bold=True, mono=True),
        mono_small=load_font(max(9, int(15 * scale)), bold=False, mono=True),
        button=load_font(max(10, int(19 * scale)), bold=True),
    )


def _draw_clipped_text(
    canvas: Image.Image,
    pos: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
    reveal_t: float,
) -> None:
    """Reveal text rising cleanly out of an invisible baseline clip mask."""
    if not text:
        return
    t = ease_out_quart(max(0.0, min(1.0, reveal_t)))
    if t <= 0.01:
        return
    if t >= 0.995:
        ImageDraw.Draw(canvas).text(pos, text, font=font, fill=fill)
        return

    probe = ImageDraw.Draw(canvas)
    bbox = probe.textbbox((0, 0), text, font=font)
    tw = max(4, int(math.ceil(bbox[2] - bbox[0])) + 4)
    th = max(4, int(math.ceil(bbox[3] - bbox[1])) + 4)
    y_off = int((1.0 - t) * th * 0.78)
    alpha = int(255 * min(1.0, t * 1.45))

    strip = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(strip)
    sdraw.text((-bbox[0] + 2, -bbox[1] + 2 + y_off), text, font=font, fill=(*fill, alpha))
    paste_x = int(round(pos[0] + bbox[0] - 2))
    paste_y = int(round(pos[1] + bbox[1] - 2))
    canvas.paste(strip, (paste_x, paste_y), strip)


def _draw_star_icon(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    fill: tuple[int, int, int],
) -> None:
    """Draw a crisp 5-point vector star without relying on font glyphs."""
    pts: list[tuple[float, float]] = []
    inner = radius * 0.44
    for i in range(10):
        angle = math.radians(-90 + i * 36)
        r = radius if i % 2 == 0 else inner
        pts.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    draw.polygon(pts, fill=fill)


def _draw_spinner_arc(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    angle_deg: float,
    color: tuple[int, int, int],
    width_px: int = 2,
) -> None:
    """Draw a clean 250-degree geometric progress arc."""
    draw.arc(
        (cx - radius, cy - radius, cx + radius, cy + radius),
        start=angle_deg,
        end=angle_deg + 250.0,
        fill=color,
        width=max(2, width_px),
    )


def _draw_check_icon(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    size: float,
    color: tuple[int, int, int],
    width_px: int = 2,
    progress: float = 1.0,
) -> None:
    """Draw a crisp vector checkmark with optional stroke-draw progress."""
    clamped = max(0.0, min(1.0, progress))
    if clamped <= 0.02:
        return

    p1 = (x, y + size * 0.55)
    p2 = (x + size * 0.38, y + size * 0.90)
    p3 = (x + size, y + size * 0.15)
    w_px = max(2, width_px)

    if clamped <= 0.40:
        local = clamped / 0.40
        mid = (p1[0] + (p2[0] - p1[0]) * local, p1[1] + (p2[1] - p1[1]) * local)
        draw.line([p1, mid], fill=color, width=w_px, joint="curve")
    elif clamped < 0.99:
        local = (clamped - 0.40) / 0.60
        tip = (p2[0] + (p3[0] - p2[0]) * local, p2[1] + (p3[1] - p2[1]) * local)
        draw.line([p1, p2, tip], fill=color, width=w_px, joint="curve")
    else:
        draw.line([p1, p2, p3], fill=color, width=w_px, joint="curve")


def _line_height(draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> int:
    bbox = draw.textbbox((0, 0), "Ag", font=font)
    return max(12, int((bbox[3] - bbox[1]) * 1.36))


def _fit_title_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    base_size: int,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(16, base_size)
    while size > 16:
        font = load_font(size, bold=True)
        if draw.textlength(text, font=font) <= max_width:
            return font
        size = int(size * 0.88)
    return load_font(16, bold=True)


def _draw_chrome_hud(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    scene_num: int,
    total_scenes: int,
    progress: float,
    theme: ThemePalette,
    fonts: _FontSet,
) -> None:
    """Draw signature top-right mono scene index and bottom hairline scrubber."""
    margin_x = max(16, int(width * 0.06))
    margin_y = max(12, int(height * 0.05))
    label = f"0{scene_num} / 0{total_scenes}"
    lw = draw.textlength(label, font=fonts.mono_small)
    draw.text((width - margin_x - lw, margin_y), label, font=fonts.mono_small, fill=theme.text_muted)

    bar_h = max(2, height // 240)
    draw.rectangle((0, height - bar_h, width, height), fill=theme.card_border)
    fill_w = int(width * max(0.0, min(1.0, progress)))
    if fill_w > 0:
        draw.rectangle((0, height - bar_h, fill_w, height), fill=theme.accent_primary)


def _parse_star_count(raw: str) -> int | None:
    cleaned = raw.replace("★", "").strip().lower()
    if not cleaned:
        return None
    try:
        if cleaned.endswith("k"):
            return int(float(cleaned[:-1]) * 1_000)
        if cleaned.endswith("m"):
            return int(float(cleaned[:-1]) * 1_000_000)
        return int(cleaned.replace(",", ""))
    except ValueError:
        return None


def _format_star_tween(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k"
    return str(count)


def _build_meta_line(script: PromoScript, star_tween_t: float = 1.0) -> str:
    parts: list[str] = []
    if "language" in script.stats:
        parts.append(script.stats["language"])
    if "license" in script.stats:
        parts.append(script.stats["license"])
    if "stars" in script.stats:
        raw_stars = script.stats["stars"].replace("★", "").strip()
        target_n = _parse_star_count(raw_stars)
        if target_n is not None and star_tween_t < 0.99:
            val = int(round(target_n * ease_out_quart(star_tween_t)))
            parts.append(f"{_format_star_tween(val)} stars")
        else:
            parts.append(f"{raw_stars} stars")
    if "forks" in script.stats:
        forks = script.stats["forks"].replace("⑂", "").strip()
        parts.append(f"{forks} forks")
    return "  ·  ".join(parts) if parts else script.repo_url


def _render_hero_scene(
    img: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> None:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    margin_x = max(20, int(w * 0.06))
    is_wide = w > h

    e1 = ease_out_quart(min(1.0, scene_t / 0.28))
    e2 = ease_out_quart(max(0.0, min(1.0, (scene_t - 0.10) / 0.30)))
    e3 = ease_out_quart(max(0.0, min(1.0, (scene_t - 0.16) / 0.30)))
    rise = max(6, int(h * 0.02))

    if is_wide:
        left_w = int(w * 0.48)
        left_x = margin_x
        top_y = int(h * 0.25)
    else:
        left_w = w - margin_x * 2
        left_x = margin_x
        top_y = int(h * 0.16)

    # Eyebrow: owner / repo in quiet mono
    eyebrow = script.full_name.replace("/", " / ")
    _draw_clipped_text(img, (left_x, top_y), eyebrow, fonts.eyebrow, theme.text_muted, e1)

    # Repo title via baseline clip reveal
    title_font = _fit_title_font(draw, script.repo_name, left_w, int(min(w, h) * 0.088))
    title_bbox = draw.textbbox((0, 0), script.repo_name, font=title_font)
    title_h = title_bbox[3] - title_bbox[1]
    title_y = top_y + _line_height(draw, fonts.eyebrow) + max(8, h // 60)
    _draw_clipped_text(img, (left_x, title_y), script.repo_name, title_font, theme.text_primary, scene_t / 0.30)

    # Tagline lines
    tag_lines = wrap_text(draw, script.tagline, fonts.subtitle, left_w, max_lines=3)
    tag_lh = _line_height(draw, fonts.subtitle)
    tag_y = title_y + title_h + max(14, h // 36)
    for idx, line in enumerate(tag_lines):
        lt = max(0.0, min(1.0, (scene_t - 0.10 - idx * 0.05) / 0.28))
        _draw_clipped_text(img, (left_x, tag_y + idx * tag_lh), line, fonts.subtitle, theme.text_secondary, lt)

    # Quiet mono meta row with optional star count tween
    meta_text = _build_meta_line(script, star_tween_t=max(0.0, min(1.0, (scene_t - 0.14) / 0.44)))
    meta_y = tag_y + len(tag_lines) * tag_lh + max(16, h // 32)
    draw.text(
        (left_x, meta_y),
        meta_text,
        font=fonts.mono_small,
        fill=lerp_color(theme.bg_top, theme.text_muted, e2),
    )

    # Living cli preview card
    if e3 <= 0.03:
        return

    if is_wide:
        card_x = left_x + left_w + max(20, int(w * 0.04))
        card_w = w - margin_x - card_x
        card_h = int(h * 0.44)
        card_y = (h - card_h) // 2 + int((1.0 - e3) * rise)
    else:
        card_x = margin_x
        card_w = w - margin_x * 2
        card_y = meta_y + _line_height(draw, fonts.mono_small) + max(24, h // 24) + int((1.0 - e3) * rise)
        card_h = min(int(h * 0.28), h - card_y - max(28, int(h * 0.08)))

    if card_w < 120 or card_h < 80:
        return

    radius = max(8, min(w, h) // 56)
    border_c = lerp_color(theme.bg_top, theme.card_border, e3)
    surface_c = lerp_color(theme.bg_top, theme.terminal_bg, e3)
    header_c = lerp_color(theme.bg_top, theme.terminal_header, e3)

    draw.rounded_rectangle(
        (card_x, card_y, card_x + card_w, card_y + card_h),
        radius=radius,
        fill=surface_c,
        outline=border_c,
        width=1,
    )
    header_h = max(20, int(card_h * 0.14))
    draw.rounded_rectangle((card_x, card_y, card_x + card_w, card_y + header_h), radius=radius, fill=header_c)
    draw.rectangle((card_x, card_y + header_h // 2, card_x + card_w, card_y + header_h), fill=header_c)
    draw.line((card_x, card_y + header_h, card_x + card_w, card_y + header_h), fill=border_c, width=1)

    # Live status dot + label in preview header
    dot_r = max(3, header_h // 7)
    dot_x = card_x + max(12, card_w // 22)
    dot_y = card_y + header_h // 2
    dot_color = theme.terminal_green if scene_t >= 0.76 else theme.accent_primary
    draw.ellipse((dot_x - dot_r, dot_y - dot_r, dot_x + dot_r, dot_y + dot_r), fill=dot_color)
    hdr_txt = "cli preview"
    ht_bbox = draw.textbbox((0, 0), hdr_txt, font=fonts.mono_small)
    draw.text(
        (dot_x + dot_r * 3, dot_y - (ht_bbox[3] - ht_bbox[1]) / 2 - 1),
        hdr_txt,
        font=fonts.mono_small,
        fill=lerp_color(theme.bg_top, theme.text_muted, e3),
    )

    pad = max(12, int(card_w * 0.06))
    cmd_y = card_y + header_h + max(16, int(card_h * 0.14))
    lh = _line_height(draw, fonts.mono_small)
    type_t = max(0.0, min(1.0, (scene_t - 0.20) / 0.38))
    typed_cmd = script.install_cmd[: int(len(script.install_cmd) * type_t)]
    _draw_terminal_cmd_line(
        draw,
        card_x + pad,
        cmd_y,
        typed_cmd,
        theme,
        fonts,
        card_w - pad * 2,
        show_cursor=(0.20 <= scene_t < 0.60),
        fade=e3,
        use_small=True,
    )

    # Animated spinner -> self-drawing checkmark + timing
    if scene_t >= 0.60 and card_h > header_h + lh * 3:
        out_y = cmd_y + int(lh * 1.65)
        icon_r = max(4, int(lh * 0.28))
        icon_cx = card_x + pad + icon_r
        icon_cy = out_y + lh * 0.45

        if scene_t < 0.76:
            spin_angle = (scene_t - 0.60) * 2200.0
            _draw_spinner_arc(draw, icon_cx, icon_cy, icon_r, spin_angle, theme.accent_primary)
            draw.text(
                (card_x + pad + icon_r * 2 + 10, out_y),
                "installing...",
                font=fonts.mono_small,
                fill=theme.text_muted,
            )
        else:
            chk_t = max(0.0, min(1.0, (scene_t - 0.76) / 0.12))
            _draw_check_icon(
                draw,
                card_x + pad,
                out_y + 3,
                max(8, int(lh * 0.50)),
                theme.terminal_green,
                progress=chk_t,
            )
            out_line = script.terminal_output[0].lstrip("✓ ").strip() if script.terminal_output else "Ready"
            timing_txt = "0.4s"
            tw_time = draw.textlength(timing_txt, font=fonts.mono_small)
            avail = card_w - pad * 2 - 22 - int(tw_time) - 8
            wrapped = wrap_text(draw, out_line, fonts.mono_small, avail, max_lines=1)
            if wrapped:
                draw.text(
                    (card_x + pad + 18, out_y),
                    wrapped[0],
                    font=fonts.mono_small,
                    fill=lerp_color(surface_c, theme.terminal_text, min(1.0, (scene_t - 0.76) / 0.14)),
                )
            draw.text(
                (card_x + card_w - pad - tw_time, out_y),
                timing_txt,
                font=fonts.mono_small,
                fill=theme.text_muted,
            )


def _render_hook_scene(
    img: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> None:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    margin_x = max(24, int(w * 0.10))
    content_w = w - margin_x * 2

    rule_e = ease_out_quart(min(1.0, scene_t / 0.34))
    hook_lines = wrap_text(draw, script.hook, fonts.section_title, content_w - 24, max_lines=4)
    lh = _line_height(draw, fonts.section_title)
    eyebrow_lh = _line_height(draw, fonts.eyebrow)
    meta_lh = _line_height(draw, fonts.mono_small)
    total_h = eyebrow_lh + max(12, h // 48) + len(hook_lines) * lh + max(20, h // 32) + meta_lh
    top_y = int((h - total_h) * 0.48)

    # Vertical 2px accent rule drawing downward
    rule_x = margin_x
    rule_h = int(total_h * rule_e)
    draw.rectangle((rule_x, top_y, rule_x + max(2, w // 420), top_y + rule_h), fill=theme.accent_primary)

    text_x = rule_x + max(16, w // 48)
    _draw_clipped_text(img, (text_x, top_y), "Overview", fonts.eyebrow, theme.text_muted, scene_t / 0.24)

    line_start_y = top_y + eyebrow_lh + max(12, h // 48)
    for idx, line in enumerate(hook_lines):
        lt = max(0.0, min(1.0, (scene_t - 0.08 - idx * 0.06) / 0.28))
        _draw_clipped_text(img, (text_x, line_start_y + idx * lh), line, fonts.section_title, theme.text_primary, lt)

    # Sweeping horizontal hairline rule + quiet metadata underneath
    line_y = line_start_y + len(hook_lines) * lh + max(14, h // 42)
    sweep_e = ease_out_quart(max(0.0, min(1.0, (scene_t - 0.28) / 0.34)))
    if sweep_e > 0.02:
        max_rule_w = w - margin_x - text_x
        draw.line((text_x, line_y, text_x + int(max_rule_w * sweep_e), line_y), fill=theme.card_border, width=1)
        meta = _build_meta_line(script)
        _draw_clipped_text(
            img,
            (text_x, line_y + max(10, h // 64)),
            meta,
            fonts.mono_small,
            theme.text_muted,
            max(0.0, (scene_t - 0.34) / 0.26),
        )


def _compute_gliding_focus(scene_t: float) -> float:
    """Return smooth row focus index in [0.0, 2.0] gliding between rows."""
    if scene_t < 0.32:
        return 0.0
    if scene_t < 0.45:
        return ease_out_quart((scene_t - 0.32) / 0.13)
    if scene_t < 0.66:
        return 1.0
    if scene_t < 0.79:
        return 1.0 + ease_out_quart((scene_t - 0.66) / 0.13)
    return 2.0


def _render_features_scene(
    img: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> None:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    margin_x = max(20, int(w * 0.08))
    header_e = ease_out_quart(min(1.0, scene_t / 0.24))

    header_y = int(h * 0.14)
    _draw_clipped_text(img, (margin_x, header_y), "Features", fonts.eyebrow, theme.text_muted, scene_t / 0.22)

    title_y = header_y + _line_height(draw, fonts.eyebrow) + max(4, h // 120)
    _draw_clipped_text(
        img,
        (margin_x, title_y),
        f"Inside {script.repo_name}",
        fonts.section_title,
        theme.text_primary,
        max(0.0, (scene_t - 0.04) / 0.26),
    )

    panel_x0 = margin_x
    panel_x1 = w - margin_x
    panel_y0 = title_y + _line_height(draw, fonts.section_title) + max(16, h // 30)
    panel_h = min(int(h * 0.56), h - panel_y0 - max(28, int(h * 0.09)))
    panel_y1 = panel_y0 + panel_h
    radius = max(10, min(w, h) // 48)

    panel_e = ease_out_quart(min(1.0, scene_t / 0.24))
    draw.rounded_rectangle(
        (panel_x0, panel_y0, panel_x1, panel_y1),
        radius=radius,
        fill=lerp_color(theme.bg_top, theme.card_bg, panel_e),
        outline=lerp_color(theme.bg_top, theme.card_border, panel_e),
        width=1,
    )

    features = script.features[:3]
    row_h = panel_h / 3.0
    pad_x = max(16, int((panel_x1 - panel_x0) * 0.04))
    idx_col_w = max(28, int(draw.textlength("03", font=fonts.mono_bold) + pad_x))
    is_portrait = h > w

    focus_pos = _compute_gliding_focus(scene_t)
    row_active_bg = _step_surface(theme.card_bg, 7)

    # Row highlight surfaces + hairline dividers
    inset = min(4, max(1, int(row_h * 0.12)))
    for idx in range(3):
        ry0 = int(panel_y0 + idx * row_h)
        ry1 = int(panel_y0 + (idx + 1) * row_h)
        focus_w = max(0.0, 1.0 - abs(focus_pos - idx))
        if focus_w > 0.02 and panel_e > 0.3 and (ry1 - inset) > (ry0 + inset + 2):
            fill_c = lerp_color(theme.card_bg, row_active_bg, focus_w * panel_e)
            draw.rounded_rectangle(
                (panel_x0 + inset, ry0 + inset, panel_x1 - inset, ry1 - inset),
                radius=max(2, radius - inset),
                fill=fill_c,
            )
        if idx > 0:
            draw.line((panel_x0, ry0, panel_x1, ry0), fill=theme.card_border, width=1)

    # Gliding 3px left accent indicator bar
    if panel_e > 0.2:
        tick_h = max(12, int(row_h * 0.44))
        tick_y0 = int(panel_y0 + (focus_pos + 0.5) * row_h - tick_h / 2)
        draw.rectangle(
            (panel_x0, tick_y0, panel_x0 + max(3, w // 320), tick_y0 + tick_h),
            fill=lerp_color(theme.bg_top, theme.accent_primary, header_e),
        )

    for idx, (title, detail) in enumerate(features):
        ry0 = int(panel_y0 + idx * row_h)
        ry1 = int(panel_y0 + (idx + 1) * row_h)
        row_t = max(0.0, min(1.0, (scene_t - 0.08 - idx * 0.14) / 0.24))
        row_e = ease_out_quart(row_t)
        if row_e <= 0.02:
            continue

        focus_w = max(0.0, 1.0 - abs(focus_pos - idx))
        row_bg_base = lerp_color(theme.card_bg, row_active_bg, focus_w)
        num_target = lerp_color(theme.text_muted, theme.accent_primary, focus_w)
        title_target = lerp_color(theme.text_secondary, theme.text_primary, max(0.55, focus_w))
        detail_target = lerp_color(theme.text_muted, theme.text_secondary, max(0.50, focus_w))

        num_fg = lerp_color(row_bg_base, num_target, row_e)
        text_x = panel_x0 + pad_x + idx_col_w

        if is_portrait:
            text_w = panel_x1 - pad_x - text_x
            t_lines = wrap_text(draw, title, fonts.row_title, text_w, max_lines=1)
            tlh = _line_height(draw, fonts.row_title)
            ty = ry0 + int(row_h * 0.22)
            draw.text((panel_x0 + pad_x, ty + 2), f"0{idx + 1}", font=fonts.mono_bold, fill=num_fg)
            if t_lines:
                _draw_clipped_text(img, (text_x, ty), t_lines[0], fonts.row_title, title_target, row_t)
            d_lines = wrap_text(draw, detail, fonts.body, text_w, max_lines=2)
            dlh = _line_height(draw, fonts.body)
            dy = ty + tlh + 4
            for di, dline in enumerate(d_lines):
                if dy + (di + 1) * dlh <= ry1 - 6:
                    _draw_clipped_text(img, (text_x, dy + di * dlh), dline, fonts.body, detail_target, row_t)
        else:
            title_col_w = int((panel_x1 - text_x - pad_x) * 0.36)
            detail_x = text_x + title_col_w + pad_x // 2
            detail_w = panel_x1 - pad_x - detail_x

            t_lines = wrap_text(draw, title, fonts.row_title, title_col_w, max_lines=2)
            tlh = _line_height(draw, fonts.row_title)
            ty = ry0 + int((row_h - len(t_lines) * tlh) / 2)
            draw.text((panel_x0 + pad_x, ty + 2), f"0{idx + 1}", font=fonts.mono_bold, fill=num_fg)
            for ti, tline in enumerate(t_lines):
                _draw_clipped_text(img, (text_x, ty + ti * tlh), tline, fonts.row_title, title_target, row_t)

            d_lines = wrap_text(draw, detail, fonts.body, detail_w, max_lines=2)
            dlh = _line_height(draw, fonts.body)
            dy = ry0 + int((row_h - len(d_lines) * dlh) / 2)
            for di, dline in enumerate(d_lines):
                _draw_clipped_text(img, (detail_x, dy + di * dlh), dline, fonts.body, detail_target, row_t)


def _render_terminal_scene(
    img: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> None:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    margin_x = max(20, int(w * 0.08))
    ease = ease_out_quart(min(1.0, scene_t / 0.22))
    rise = max(6, int(h * 0.018))

    head_y = int(h * 0.12)
    _draw_clipped_text(img, (margin_x, head_y), "Quickstart", fonts.eyebrow, theme.text_muted, scene_t / 0.22)

    win_x0 = margin_x
    win_x1 = w - margin_x
    win_w = win_x1 - win_x0
    win_y0 = head_y + _line_height(draw, fonts.eyebrow) + max(12, h // 48) + int((1.0 - ease) * rise)
    win_h = min(int(h * 0.64), h - win_y0 - max(28, int(h * 0.09)))
    win_y1 = win_y0 + win_h
    radius = max(10, min(w, h) // 48)
    header_h = max(24, int(win_h * 0.10))

    draw.rounded_rectangle(
        (win_x0, win_y0, win_x1, win_y1),
        radius=radius,
        fill=theme.terminal_bg,
        outline=theme.card_border,
        width=1,
    )
    draw.rounded_rectangle((win_x0, win_y0, win_x1, win_y0 + header_h), radius=radius, fill=theme.terminal_header)
    draw.rectangle((win_x0, win_y0 + header_h // 2, win_x1, win_y0 + header_h), fill=theme.terminal_header)
    draw.line((win_x0, win_y0 + header_h, win_x1, win_y0 + header_h), fill=theme.card_border, width=1)

    dot_r = max(3, header_h // 7)
    dot_y = win_y0 + header_h // 2
    dot_c = (74, 80, 92)
    for idx in range(3):
        dot_x = win_x0 + header_h // 2 + idx * (dot_r * 3)
        draw.ellipse((dot_x - dot_r, dot_y - dot_r, dot_x + dot_r, dot_y + dot_r), fill=dot_c)

    win_title = f"{script.repo_name} — zsh"
    wt_w = draw.textlength(win_title, font=fonts.mono_small)
    wt_bbox = draw.textbbox((0, 0), win_title, font=fonts.mono_small)
    draw.text(
        (w / 2 - wt_w / 2, dot_y - (wt_bbox[3] - wt_bbox[1]) / 2 - 1),
        win_title,
        font=fonts.mono_small,
        fill=theme.text_muted,
    )

    pad_x = max(16, int(win_w * 0.045))
    cursor_y = win_y0 + header_h + max(18, int(win_h * 0.07))
    lh = _line_height(draw, fonts.mono)
    max_term_w = win_w - pad_x * 2
    blink_on = int(scene_t * 9.0) % 2 == 0

    cmd1 = script.install_cmd
    cmd2 = script.run_cmd
    t1 = max(0.0, min(1.0, (scene_t - 0.06) / 0.22))
    prog_t = max(0.0, min(1.0, (scene_t - 0.30) / 0.16))
    t2 = max(0.0, min(1.0, (scene_t - 0.50) / 0.18))

    typed1 = cmd1[: int(len(cmd1) * t1)]
    _draw_terminal_cmd_line(
        draw,
        win_x0 + pad_x,
        cursor_y,
        typed1,
        theme,
        fonts,
        max_term_w,
        show_cursor=(t1 < 1.0 or (0.28 <= scene_t < 0.30 and blink_on)),
    )
    cursor_y += int(lh * 1.4)

    # Spinner + inline progress bar + live elapsed timer
    if scene_t >= 0.28 and cursor_y + lh < win_y1 - 16:
        pct = int(round(ease_out_cubic(prog_t) * 100))
        elapsed = 0.8 * ease_out_cubic(prog_t)
        ind_r = max(4, lh // 4)
        ind_cx = win_x0 + pad_x + ind_r
        ind_cy = cursor_y + lh * 0.45

        if pct < 100:
            _draw_spinner_arc(draw, ind_cx, ind_cy, ind_r, (scene_t - 0.28) * 2400.0, theme.accent_primary)
        else:
            chk_prog = max(0.0, min(1.0, (scene_t - 0.46) / 0.08))
            _draw_check_icon(
                draw,
                win_x0 + pad_x,
                cursor_y + lh * 0.20,
                max(8, int(lh * 0.48)),
                theme.terminal_green,
                progress=chk_prog,
            )

        bar_x = win_x0 + pad_x + ind_r * 2 + 10
        bar_w = min(int(max_term_w * 0.40), 240)
        bar_h = max(6, lh // 3)
        bar_y = cursor_y + max(4, (lh - bar_h) // 2)
        draw.rounded_rectangle((bar_x, bar_y, bar_x + bar_w, bar_y + bar_h), radius=bar_h // 2, fill=theme.card_border)
        fill_bar_w = int(bar_w * ease_out_cubic(prog_t))
        if fill_bar_w > 0:
            draw.rounded_rectangle(
                (bar_x, bar_y, bar_x + fill_bar_w, bar_y + bar_h),
                radius=bar_h // 2,
                fill=theme.terminal_green if pct == 100 else theme.accent_primary,
            )
        pct_text = f"{pct:3d}%  ready ({elapsed:.1f}s)" if pct == 100 else f"{pct:3d}%  installing ({elapsed:.1f}s)"
        draw.text(
            (bar_x + bar_w + 14, cursor_y + 1),
            pct_text,
            font=fonts.mono_small,
            fill=theme.terminal_green if pct == 100 else theme.text_muted,
        )
        cursor_y += int(lh * 1.45)

    if scene_t >= 0.48 and cursor_y + lh < win_y1 - 16:
        typed2 = cmd2[: int(len(cmd2) * t2)]
        _draw_terminal_cmd_line(
            draw,
            win_x0 + pad_x,
            cursor_y,
            typed2,
            theme,
            fonts,
            max_term_w,
            show_cursor=(t2 < 1.0 or (scene_t >= 0.88 and blink_on)),
        )
        cursor_y += int(lh * 1.5)

    timings = ("120ms", "240ms", "310ms")
    for idx, raw_line in enumerate(script.terminal_output[:3]):
        appear_at = 0.70 + idx * 0.07
        if scene_t < appear_at or cursor_y + lh > win_y1 - 12:
            continue
        line_t = max(0.0, min(1.0, (scene_t - appear_at) / 0.14))
        clean = raw_line.lstrip("✓ ").strip()
        icon_size = max(9, int(lh * 0.50))
        _draw_check_icon(
            draw,
            win_x0 + pad_x,
            cursor_y + lh * 0.20,
            icon_size,
            theme.terminal_green,
            progress=min(1.0, line_t * 1.3),
        )
        timing_str = timings[idx]
        tw_time = draw.textlength(timing_str, font=fonts.mono_small)
        wrapped = wrap_text(draw, clean, fonts.mono, max_term_w - icon_size - int(tw_time) - 28, max_lines=1)
        if wrapped:
            _draw_clipped_text(
                img,
                (win_x0 + pad_x + icon_size + 12, cursor_y),
                wrapped[0],
                fonts.mono,
                theme.terminal_text,
                line_t,
            )
        draw.text(
            (win_x1 - pad_x - tw_time, cursor_y + 2),
            timing_str,
            font=fonts.mono_small,
            fill=lerp_color(theme.terminal_bg, theme.text_muted, ease_out_quart(line_t)),
        )
        cursor_y += int(lh * 1.32)


def _fit_chars(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> str:
    """Truncate text character-by-character with ellipsis to fit max_width."""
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


def _draw_terminal_cmd_line(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    cmd_text: str,
    theme: ThemePalette,
    fonts: _FontSet,
    max_width: int,
    show_cursor: bool,
    fade: float = 1.0,
    use_small: bool = False,
) -> None:
    font_main = fonts.mono_small if use_small else fonts.mono
    font_prompt = fonts.mono_small if use_small else fonts.mono_bold
    prompt = "$ "
    prompt_w = draw.textlength(prompt, font=font_prompt)
    prompt_fg = lerp_color(theme.terminal_bg, theme.accent_primary, fade)
    text_fg = lerp_color(theme.terminal_bg, theme.terminal_text, fade)

    draw.text((x, y), prompt, font=font_prompt, fill=prompt_fg)
    shown = _fit_chars(draw, cmd_text, font_main, max_width - int(prompt_w) - 12)
    draw.text((x + prompt_w, y), shown, font=font_main, fill=text_fg)
    if show_cursor:
        cx = x + prompt_w + draw.textlength(shown, font=font_main) + 3
        bbox = draw.textbbox((0, 0), "A", font=font_main)
        ch = max(9, bbox[3] - bbox[1])
        draw.rectangle((cx, y + 2, cx + max(4, ch // 2), y + ch + 2), fill=theme.accent_primary)


def _render_outro_scene(
    img: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> None:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    ease = ease_out_quart(min(1.0, scene_t / 0.28))
    rise = max(6, int(h * 0.018))

    title_font = _fit_title_font(draw, script.repo_name, int(w * 0.78), int(min(w, h) * 0.082))
    tw = draw.textlength(script.repo_name, font=title_font)
    title_y = int(h * 0.32)
    _draw_clipped_text(img, (w / 2 - tw / 2, title_y), script.repo_name, title_font, theme.text_primary, scene_t / 0.26)

    url_lines = wrap_text(draw, script.repo_url, fonts.mono, int(w * 0.84), max_lines=1)
    if url_lines:
        uw = draw.textlength(url_lines[0], font=fonts.mono)
        _draw_clipped_text(
            img,
            (w / 2 - uw / 2, int(h * 0.46)),
            url_lines[0],
            fonts.mono,
            theme.text_secondary,
            max(0.0, (scene_t - 0.06) / 0.26),
        )

    btn_e = ease_out_quart(max(0.0, min(1.0, (scene_t - 0.12) / 0.26)))
    if btn_e <= 0.05:
        return

    # Tactile press micro-interaction at t = 0.52..0.72
    if 0.52 <= scene_t <= 0.72:
        press_phase = (scene_t - 0.52) / 0.20
        press_offset = int(round(2.0 * math.sin(press_phase * math.pi)))
    else:
        press_offset = 0

    star_fill_t = ease_out_quart(max(0.0, min(1.0, (scene_t - 0.60) / 0.18)))
    label_text = "Starred on GitHub" if scene_t >= 0.64 else (script.cta_text.replace("★", "").strip() or "Star on GitHub")

    text_w = draw.textlength(label_text, font=fonts.button)
    bbox = draw.textbbox((0, 0), "Ag", font=fonts.button)
    text_h = bbox[3] - bbox[1]
    pad_x = max(18, w // 52)
    pad_y = max(10, h // 64)
    icon_w = int(text_h * 1.2)
    btn_w = text_w + icon_w + pad_x * 2
    btn_h = text_h + pad_y * 2
    bx0 = w / 2 - btn_w / 2
    by0 = h * 0.62 - btn_h / 2 + int((1.0 - btn_e) * (rise * 0.7)) + press_offset

    bg_btn = lerp_color(theme.bg_top, theme.cta_bg, btn_e)
    if press_offset > 0:
        bg_btn = _step_surface(bg_btn, 14)

    draw.rounded_rectangle(
        (bx0, by0, bx0 + btn_w, by0 + btn_h),
        radius=max(6, min(10, int(btn_h * 0.22))),
        fill=bg_btn,
    )
    fg = lerp_color(theme.bg_top, theme.cta_text, btn_e)
    star_color = lerp_color(fg, _STAR_AMBER, star_fill_t)
    _draw_star_icon(draw, bx0 + pad_x + icon_w * 0.35, by0 + btn_h / 2, text_h * 0.42, star_color)
    draw.text((bx0 + pad_x + icon_w, by0 + pad_y - bbox[1] * 0.15), label_text, font=fonts.button, fill=fg)


def _render_scene_frame(
    bg_base: Image.Image,
    scene_name: str,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> Image.Image:
    frame = bg_base.copy()
    if scene_name == "hero":
        _render_hero_scene(frame, script, theme, fonts, scene_t)
    elif scene_name == "hook":
        _render_hook_scene(frame, script, theme, fonts, scene_t)
    elif scene_name == "features":
        _render_features_scene(frame, script, theme, fonts, scene_t)
    elif scene_name == "terminal":
        _render_terminal_scene(frame, script, theme, fonts, scene_t)
    else:
        _render_outro_scene(frame, script, theme, fonts, scene_t)
    return frame


def _shift_frame_y(frame: Image.Image, dy: int, bg_color: tuple[int, int, int]) -> Image.Image:
    """Shift a frame vertically without wrap-around artifacts."""
    if dy == 0:
        return frame
    shifted = Image.new("RGB", frame.size, bg_color)
    shifted.paste(frame, (0, dy))
    return shifted


def _sanitize_stem(raw: str) -> str:
    """Strip directory components and unsafe characters from an output stem."""
    name = Path(raw).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip(".-")
    return cleaned or "promo"


def render_promo(
    script: PromoScript,
    config: RenderConfig,
    progress_cb: Callable[[int, int], None] | None = None,
) -> RenderResult:
    """Render the promo script to MP4 and/or optimized GIF."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    stem = _sanitize_stem(config.file_stem or f"{script.repo_name}-promo")
    mp4_path = config.output_dir / f"{stem}.mp4" if config.output_format in ("both", "mp4") else None
    gif_path = config.output_dir / f"{stem}.gif" if config.output_format in ("both", "gif") else None

    theme = get_theme(config.theme)
    bg_base = _build_background(config.width, config.height, theme)
    fonts = _build_fonts(config.width, config.height)

    scene_frames: list[tuple[str, int]] = []
    for name, sec in SCENE_DURATIONS:
        count = max(1, int(round(sec * config.fps)))
        scene_frames.append((name, count))
    total_frames = sum(count for _, count in scene_frames)
    total_scenes = len(scene_frames)

    mp4_writer = None
    if mp4_path is not None:
        mp4_writer = imageio.get_writer(
            str(mp4_path),
            fps=config.fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=8,
            ffmpeg_log_level="error",
        )

    gif_frames: list[Image.Image] = []
    gif_step = max(1, config.fps // 12)
    gif_height = max(2, int(round(config.height * (config.gif_width / config.width))))
    trans_frames = max(1, int(round(0.35 * config.fps)))
    shift_px = max(4, min(14, config.height // 52))

    frame_idx = 0
    prev_end_frame: Image.Image | None = None
    try:
        for scene_idx, (scene_name, count) in enumerate(scene_frames):
            fade_len = min(trans_frames, max(1, count // 3)) if scene_idx > 0 else 0
            last_scene_frame: Image.Image | None = None

            for local_idx in range(count):
                scene_t = local_idx / max(1, count - 1) if count > 1 else 1.0
                global_t = frame_idx / max(1, total_frames - 1)

                curr_frame = _render_scene_frame(bg_base, scene_name, script, theme, fonts, scene_t)
                last_scene_frame = curr_frame

                if prev_end_frame is not None and local_idx < fade_len:
                    blend_alpha = ease_in_out_cubic((local_idx + 1) / (fade_len + 1))
                    out_dy = -int(round(shift_px * blend_alpha))
                    in_dy = int(round(shift_px * (1.0 - blend_alpha)))
                    prev_shifted = _shift_frame_y(prev_end_frame, out_dy, theme.bg_top)
                    curr_shifted = _shift_frame_y(curr_frame, in_dy, theme.bg_top)
                    composed = Image.blend(prev_shifted, curr_shifted, blend_alpha)
                else:
                    composed = curr_frame

                draw = ImageDraw.Draw(composed)
                _draw_chrome_hud(
                    draw,
                    config.width,
                    config.height,
                    scene_idx + 1,
                    total_scenes,
                    global_t,
                    theme,
                    fonts,
                )

                if mp4_writer is not None:
                    mp4_writer.append_data(np.asarray(composed))

                if gif_path is not None and (frame_idx % gif_step == 0 or frame_idx == total_frames - 1):
                    small = composed.resize((config.gif_width, gif_height), Image.Resampling.LANCZOS)
                    quantized = small.quantize(colors=128, method=Image.Quantize.FASTOCTREE)
                    gif_frames.append(quantized)

                frame_idx += 1
                if progress_cb is not None:
                    progress_cb(frame_idx, total_frames)

            prev_end_frame = last_scene_frame
    finally:
        if mp4_writer is not None:
            mp4_writer.close()

    if gif_path is not None and gif_frames:
        gif_fps = max(1.0, config.fps / gif_step)
        duration_ms = max(20, int(round(1000.0 / gif_fps)))
        gif_frames[0].save(
            str(gif_path),
            save_all=True,
            append_images=gif_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )

    return RenderResult(
        mp4_path=mp4_path,
        gif_path=gif_path,
        total_frames=total_frames,
        duration_sec=total_frames / max(1, config.fps),
    )
