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


@dataclass(slots=True)
class RenderResult:
    """Paths and metadata produced by a render run."""

    mp4_path: Path | None
    gif_path: Path | None
    total_frames: int
    duration_sec: float


@dataclass(slots=True)
class _FontSet:
    badge: ImageFont.FreeTypeFont | ImageFont.ImageFont
    hero_title: ImageFont.FreeTypeFont | ImageFont.ImageFont
    section_title: ImageFont.FreeTypeFont | ImageFont.ImageFont
    subtitle: ImageFont.FreeTypeFont | ImageFont.ImageFont
    card_title: ImageFont.FreeTypeFont | ImageFont.ImageFont
    body: ImageFont.FreeTypeFont | ImageFont.ImageFont
    pill: ImageFont.FreeTypeFont | ImageFont.ImageFont
    mono: ImageFont.FreeTypeFont | ImageFont.ImageFont
    mono_bold: ImageFont.FreeTypeFont | ImageFont.ImageFont


def ease_out_cubic(t: float) -> float:
    """Smooth deceleration curve clamped to [0, 1]."""
    clamped = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - clamped) ** 3


def lerp_color(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    """Linearly interpolate between two RGB colors."""
    clamped = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * clamped),
        int(c1[1] + (c2[1] - c1[1]) * clamped),
        int(c1[2] + (c2[2] - c1[2]) * clamped),
    )


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    max_lines: int = 4,
) -> list[str]:
    """Wrap text by pixel width so it never overflows cards."""
    words = text.split()
    if not words:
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

    # Ellipsize last line if text was clipped or single word exceeded max_width
    if len(lines) == max_lines and len(" ".join(lines).split()) < len(words):
        last = lines[-1]
        while last and draw.textlength(f"{last}...", font=font) > max_width:
            last = last[:-1].rstrip()
        lines[-1] = f"{last}..." if last else "..."
    return lines


def _build_background(width: int, height: int, theme: ThemePalette) -> Image.Image:
    """Pre-render subtle vertical gradient and dot-grid once per video."""
    t_vals = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    top = np.array(theme.bg_top, dtype=np.float32)[None, None, :]
    bottom = np.array(theme.bg_bottom, dtype=np.float32)[None, None, :]
    gradient = (top * (1.0 - t_vals) + bottom * t_vals).astype(np.uint8)
    full_arr = np.broadcast_to(gradient, (height, width, 3)).copy()

    img = Image.fromarray(full_arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    step = max(28, min(width, height) // 20)
    dot_r = max(1, min(width, height) // 520)
    for y in range(step // 2, height, step):
        for x in range(step // 2, width, step):
            draw.ellipse((x - dot_r, y - dot_r, x + dot_r, y + dot_r), fill=theme.dot_grid)
    return img


def _build_fonts(width: int, height: int) -> _FontSet:
    base = min(width, height)
    scale = max(0.35, base / 720.0)
    # Slightly tighten font sizes in tall 9:16 portrait mode so lines breathe
    if height > width:
        scale *= 0.90
    return _FontSet(
        badge=load_font(max(10, int(17 * scale)), bold=True),
        hero_title=load_font(max(20, int(62 * scale)), bold=True),
        section_title=load_font(max(16, int(40 * scale)), bold=True),
        subtitle=load_font(max(12, int(28 * scale)), bold=False),
        card_title=load_font(max(12, int(24 * scale)), bold=True),
        body=load_font(max(10, int(20 * scale)), bold=False),
        pill=load_font(max(10, int(19 * scale)), bold=True),
        mono=load_font(max(10, int(20 * scale)), bold=False, mono=True),
        mono_bold=load_font(max(10, int(20 * scale)), bold=True, mono=True),
    )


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


def _draw_check_icon(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    size: float,
    color: tuple[int, int, int],
    width_px: int = 3,
) -> None:
    """Draw a crisp vector checkmark."""
    p1 = (x, y + size * 0.55)
    p2 = (x + size * 0.38, y + size * 0.90)
    p3 = (x + size, y + size * 0.15)
    draw.line([p1, p2, p3], fill=color, width=max(2, width_px), joint="curve")


def _line_height(draw: ImageDraw.ImageDraw, font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> int:
    bbox = draw.textbbox((0, 0), "Ag", font=font)
    return max(12, int((bbox[3] - bbox[1]) * 1.32))


def _fit_title_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    base_size: int,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = base_size
    while size > 18:
        font = load_font(size, bold=True)
        if draw.textlength(text, font=font) <= max_width:
            return font
        size = int(size * 0.88)
    return load_font(18, bold=True)


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int],
    border: tuple[int, int, int] | None = None,
    pad_x: int = 18,
    pad_y: int = 10,
    with_star: bool = False,
) -> None:
    text_w = draw.textlength(text, font=font)
    bbox = draw.textbbox((0, 0), "Ag", font=font)
    text_h = bbox[3] - bbox[1]
    icon_w = int(text_h * 1.15) if with_star else 0
    total_w = text_w + icon_w + pad_x * 2
    total_h = text_h + pad_y * 2
    x0 = cx - total_w / 2
    y0 = cy - total_h / 2
    x1 = cx + total_w / 2
    y1 = cy + total_h / 2
    radius = total_h / 2
    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=radius,
        fill=bg,
        outline=border,
        width=max(1, int(total_h * 0.04)) if border else 0,
    )
    text_x = x0 + pad_x + icon_w
    if with_star:
        _draw_star_icon(draw, x0 + pad_x + icon_w * 0.38, cy, text_h * 0.42, fg)
    draw.text((text_x, y0 + pad_y - bbox[1] * 0.15), text, font=font, fill=fg)


def _draw_progress_bar(
    draw: ImageDraw.ImageDraw,
    width: int,
    height: int,
    progress: float,
    theme: ThemePalette,
) -> None:
    bar_h = max(3, height // 150)
    draw.rectangle((0, height - bar_h, width, height), fill=theme.card_border)
    fill_w = int(width * max(0.0, min(1.0, progress)))
    if fill_w > 0:
        draw.rectangle((0, height - bar_h, fill_w, height), fill=theme.accent_primary)


def _render_hero_scene(
    img: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> None:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    cx = w / 2
    ease = ease_out_cubic(min(1.0, scene_t / 0.35))
    slide_y = int((1.0 - ease) * (h * 0.05))
    muted_fg = lerp_color(theme.bg_top, theme.text_muted, ease)
    primary_fg = lerp_color(theme.bg_top, theme.text_primary, ease)

    # Top pill badge
    _draw_pill(
        draw,
        cx,
        h * 0.24 + slide_y,
        "OPEN SOURCE LAUNCH",
        fonts.badge,
        bg=theme.badge_bg,
        fg=theme.badge_text,
        border=theme.accent_primary,
        pad_x=max(12, w // 60),
        pad_y=max(6, h // 90),
    )

    # Bold repo title auto-fitted to width
    title_font = _fit_title_font(draw, script.repo_name, int(w * 0.84), int(min(w, h) * 0.095))
    title_w = draw.textlength(script.repo_name, font=title_font)
    title_bbox = draw.textbbox((0, 0), script.repo_name, font=title_font)
    title_h = title_bbox[3] - title_bbox[1]
    title_y = h * 0.36 + slide_y
    draw.text((cx - title_w / 2, title_y), script.repo_name, font=title_font, fill=primary_fg)

    # Subtle accent underline growing outward
    line_half = (min(w * 0.32, max(title_w * 0.5, w * 0.14))) * ease_out_cubic(min(1.0, scene_t / 0.45))
    underline_y = title_y + title_h + max(12, h // 48)
    draw.rounded_rectangle(
        (cx - line_half, underline_y, cx + line_half, underline_y + max(3, h // 180)),
        radius=3,
        fill=theme.accent_primary,
    )

    # Tagline
    tag_lines = wrap_text(draw, script.tagline, fonts.subtitle, int(w * 0.78), max_lines=2)
    lh = _line_height(draw, fonts.subtitle)
    tag_y = underline_y + max(20, h // 28)
    for idx, line in enumerate(tag_lines):
        lw = draw.textlength(line, font=fonts.subtitle)
        draw.text((cx - lw / 2, tag_y + idx * lh), line, font=fonts.subtitle, fill=muted_fg)

    # Stats pills row
    pill_items: list[tuple[str, bool]] = []
    if "stars" in script.stats:
        pill_items.append((script.stats["stars"].replace("★", "").strip(), True))
    if "forks" in script.stats:
        pill_items.append((f"Forks {script.stats['forks'].replace('⑂', '').strip()}", False))
    if "language" in script.stats:
        pill_items.append((script.stats["language"], False))
    if "license" in script.stats:
        pill_items.append((script.stats["license"], False))

    if pill_items:
        pills_ease = ease_out_cubic(max(0.0, min(1.0, (scene_t - 0.18) / 0.35)))
        if pills_ease > 0.05:
            pill_y = h * 0.76 + int((1.0 - pills_ease) * (h * 0.03))
            pad_x = max(12, w // 70)
            pad_y = max(6, h // 100)
            gap = max(10, w // 65)
            widths = [
                draw.textlength(txt, font=fonts.pill) + pad_x * 2 + (22 if star else 0)
                for txt, star in pill_items
            ]
            # Wrap into 2 rows if portrait or narrow
            if sum(widths) + gap * (len(widths) - 1) > w * 0.86 and len(pill_items) > 2:
                rows = [pill_items[:2], pill_items[2:]]
            else:
                rows = [pill_items]

            for r_idx, row in enumerate(rows):
                r_widths = [
                    draw.textlength(txt, font=fonts.pill) + pad_x * 2 + (22 if star else 0)
                    for txt, star in row
                ]
                total_row_w = sum(r_widths) + gap * (len(row) - 1)
                cursor_x = cx - total_row_w / 2
                row_y = pill_y + r_idx * max(36, h // 16)
                for (txt, star), pw in zip(row, r_widths):
                    _draw_pill(
                        draw,
                        cursor_x + pw / 2,
                        row_y,
                        txt,
                        fonts.pill,
                        bg=theme.card_bg,
                        fg=lerp_color(theme.bg_top, theme.text_primary, pills_ease),
                        border=theme.card_border,
                        pad_x=pad_x,
                        pad_y=pad_y,
                        with_star=star,
                    )
                    cursor_x += pw + gap


def _render_hook_scene(
    img: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> None:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    ease = ease_out_cubic(min(1.0, scene_t / 0.35))
    slide_y = int((1.0 - ease) * (h * 0.06))

    card_w = int(w * 0.82)
    card_h = int(h * 0.48)
    x0 = (w - card_w) // 2
    y0 = (h - card_h) // 2 + slide_y
    x1 = x0 + card_w
    y1 = y0 + card_h
    radius = max(14, min(w, h) // 36)

    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=radius,
        fill=theme.card_bg,
        outline=theme.card_border,
        width=max(2, min(w, h) // 360),
    )

    # Top accent bar inside card
    bar_w = int((card_w - radius * 2) * ease)
    draw.rounded_rectangle(
        (x0 + radius, y0 + max(10, h // 60), x0 + radius + bar_w, y0 + max(14, h // 48)),
        radius=3,
        fill=theme.accent_secondary,
    )

    label = f"WHY {script.repo_name.upper()}"
    label_w = draw.textlength(label, font=fonts.badge)
    draw.text(
        (w / 2 - label_w / 2, y0 + card_h * 0.20),
        label,
        font=fonts.badge,
        fill=lerp_color(theme.card_bg, theme.accent_primary, ease),
    )

    hook_lines = wrap_text(draw, script.hook, fonts.section_title, int(card_w * 0.86), max_lines=4)
    lh = _line_height(draw, fonts.section_title)
    total_text_h = len(hook_lines) * lh
    start_y = y0 + card_h * 0.56 - total_text_h / 2
    text_fg = lerp_color(theme.card_bg, theme.text_primary, ease)
    for idx, line in enumerate(hook_lines):
        lw = draw.textlength(line, font=fonts.section_title)
        draw.text((w / 2 - lw / 2, start_y + idx * lh), line, font=fonts.section_title, fill=text_fg)


def _render_features_scene(
    img: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> None:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    header_ease = ease_out_cubic(min(1.0, scene_t / 0.25))

    heading = "KEY CAPABILITIES"
    hw = draw.textlength(heading, font=fonts.badge)
    draw.text(
        (w / 2 - hw / 2, h * 0.11),
        heading,
        font=fonts.badge,
        fill=lerp_color(theme.bg_top, theme.accent_primary, header_ease),
    )

    sub = f"Built inside {script.repo_name}"
    sw = draw.textlength(sub, font=fonts.section_title)
    draw.text(
        (w / 2 - sw / 2, h * 0.16),
        sub,
        font=fonts.section_title,
        fill=lerp_color(theme.bg_top, theme.text_primary, header_ease),
    )

    features = script.features[:3]
    is_portrait = h > w
    radius = max(12, min(w, h) // 42)
    border_w = max(2, min(w, h) // 400)

    if is_portrait:
        card_w = int(w * 0.84)
        card_h = int(h * 0.17)
        gap_y = int(h * 0.03)
        start_y = int(h * 0.28)
        for idx, (title, detail) in enumerate(features):
            local_t = ease_out_cubic(max(0.0, min(1.0, (scene_t - idx * 0.16) / 0.28)))
            if local_t <= 0.02:
                continue
            x0 = (w - card_w) // 2 + int((1.0 - local_t) * w * 0.08)
            y0 = start_y + idx * (card_h + gap_y)
            _draw_feature_card(
                draw, x0, y0, card_w, card_h, idx + 1, title, detail, theme, fonts, local_t, radius, border_w
            )
    else:
        margin_x = int(w * 0.06)
        gap_x = int(w * 0.025)
        card_w = (w - margin_x * 2 - gap_x * 2) // 3
        card_h = int(h * 0.50)
        y_base = int(h * 0.30)
        for idx, (title, detail) in enumerate(features):
            local_t = ease_out_cubic(max(0.0, min(1.0, (scene_t - idx * 0.16) / 0.28)))
            if local_t <= 0.02:
                continue
            x0 = margin_x + idx * (card_w + gap_x)
            y0 = y_base + int((1.0 - local_t) * h * 0.08)
            _draw_feature_card(
                draw, x0, y0, card_w, card_h, idx + 1, title, detail, theme, fonts, local_t, radius, border_w
            )


def _draw_feature_card(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    card_w: int,
    card_h: int,
    number: int,
    title: str,
    detail: str,
    theme: ThemePalette,
    fonts: _FontSet,
    alpha: float,
    radius: int,
    border_w: int,
) -> None:
    draw.rounded_rectangle(
        (x0, y0, x0 + card_w, y0 + card_h),
        radius=radius,
        fill=theme.card_bg,
        outline=theme.card_border,
        width=border_w,
    )
    pad = max(14, int(card_w * 0.09))
    badge_size = max(24, int(min(card_w, card_h) * 0.14))
    draw.rounded_rectangle(
        (x0 + pad, y0 + pad, x0 + pad + badge_size, y0 + pad + badge_size),
        radius=max(6, badge_size // 4),
        fill=theme.badge_bg,
        outline=theme.accent_primary,
        width=1,
    )
    num_txt = f"0{number}"
    nw = draw.textlength(num_txt, font=fonts.badge)
    nbbox = draw.textbbox((0, 0), num_txt, font=fonts.badge)
    nh = nbbox[3] - nbbox[1]
    draw.text(
        (x0 + pad + (badge_size - nw) / 2, y0 + pad + (badge_size - nh) / 2 - 2),
        num_txt,
        font=fonts.badge,
        fill=theme.badge_text,
    )

    title_fg = lerp_color(theme.card_bg, theme.text_primary, alpha)
    muted_fg = lerp_color(theme.card_bg, theme.text_muted, alpha)
    text_max_w = card_w - pad * 2

    title_lines = wrap_text(draw, title, fonts.card_title, text_max_w, max_lines=2)
    tlh = _line_height(draw, fonts.card_title)
    title_y = y0 + pad + badge_size + max(12, card_h // 14)
    for i, line in enumerate(title_lines):
        draw.text((x0 + pad, title_y + i * tlh), line, font=fonts.card_title, fill=title_fg)

    detail_lines = wrap_text(draw, detail, fonts.body, text_max_w, max_lines=4)
    dlh = _line_height(draw, fonts.body)
    detail_y = title_y + len(title_lines) * tlh + max(8, card_h // 20)
    for i, line in enumerate(detail_lines):
        if detail_y + (i + 1) * dlh > y0 + card_h - pad // 2:
            break
        draw.text((x0 + pad, detail_y + i * dlh), line, font=fonts.body, fill=muted_fg)


def _render_terminal_scene(
    img: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> None:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    ease = ease_out_cubic(min(1.0, scene_t / 0.25))

    heading = "QUICKSTART IN SECONDS"
    hw = draw.textlength(heading, font=fonts.badge)
    draw.text(
        (w / 2 - hw / 2, h * 0.11),
        heading,
        font=fonts.badge,
        fill=lerp_color(theme.bg_top, theme.accent_secondary, ease),
    )

    win_w = int(w * 0.84)
    win_h = int(h * 0.62)
    x0 = (w - win_w) // 2
    y0 = int(h * 0.20) + int((1.0 - ease) * h * 0.05)
    x1 = x0 + win_w
    y1 = y0 + win_h
    radius = max(12, min(w, h) // 42)
    header_h = max(28, int(win_h * 0.11))

    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=radius,
        fill=theme.terminal_bg,
        outline=theme.card_border,
        width=max(2, min(w, h) // 360),
    )
    draw.rounded_rectangle(
        (x0, y0, x1, y0 + header_h),
        radius=radius,
        fill=theme.terminal_header,
    )
    draw.rectangle((x0, y0 + header_h // 2, x1, y0 + header_h), fill=theme.terminal_header)

    # Traffic lights
    dot_r = max(4, header_h // 6)
    dot_y = y0 + header_h // 2
    for idx, color in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        dot_x = x0 + header_h // 2 + idx * (dot_r * 3)
        draw.ellipse((dot_x - dot_r, dot_y - dot_r, dot_x + dot_r, dot_y + dot_r), fill=color)

    win_title = f"bash — {script.repo_name}"
    wt_w = draw.textlength(win_title, font=fonts.badge)
    wt_bbox = draw.textbbox((0, 0), win_title, font=fonts.badge)
    draw.text(
        (w / 2 - wt_w / 2, dot_y - (wt_bbox[3] - wt_bbox[1]) / 2 - 1),
        win_title,
        font=fonts.badge,
        fill=theme.text_muted,
    )

    # Typing animation phases
    pad_x = max(18, int(win_w * 0.045))
    cursor_y = y0 + header_h + max(20, int(win_h * 0.08))
    lh = _line_height(draw, fonts.mono)
    max_term_w = win_w - pad_x * 2

    cmd1 = script.install_cmd
    cmd2 = script.run_cmd
    t1 = max(0.0, min(1.0, (scene_t - 0.10) / 0.25))
    t2 = max(0.0, min(1.0, (scene_t - 0.38) / 0.22))

    # Command 1
    typed1 = cmd1[: int(len(cmd1) * t1)]
    _draw_terminal_cmd_line(draw, x0 + pad_x, cursor_y, typed1, theme, fonts, max_term_w, show_cursor=t1 < 1.0)
    cursor_y += int(lh * 1.45)

    # Command 2
    if scene_t >= 0.36:
        typed2 = cmd2[: int(len(cmd2) * t2)]
        _draw_terminal_cmd_line(
            draw, x0 + pad_x, cursor_y, typed2, theme, fonts, max_term_w, show_cursor=t2 < 1.0
        )
        cursor_y += int(lh * 1.6)

    # Output lines
    for idx, raw_line in enumerate(script.terminal_output[:3]):
        appear_at = 0.64 + idx * 0.09
        if scene_t < appear_at:
            continue
        clean = raw_line.lstrip("✓ ").strip()
        icon_size = max(10, int(lh * 0.55))
        _draw_check_icon(draw, x0 + pad_x, cursor_y + lh * 0.18, icon_size, theme.terminal_green)
        wrapped = wrap_text(draw, clean, fonts.mono, max_term_w - icon_size - 16, max_lines=1)
        if wrapped:
            draw.text(
                (x0 + pad_x + icon_size + 12, cursor_y),
                wrapped[0],
                font=fonts.mono,
                fill=theme.terminal_text,
            )
        cursor_y += int(lh * 1.35)


def _draw_terminal_cmd_line(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    cmd_text: str,
    theme: ThemePalette,
    fonts: _FontSet,
    max_width: int,
    show_cursor: bool,
) -> None:
    prompt = "$ "
    prompt_w = draw.textlength(prompt, font=fonts.mono_bold)
    draw.text((x, y), prompt, font=fonts.mono_bold, fill=theme.accent_secondary)
    lines = wrap_text(draw, cmd_text, fonts.mono, max_width - int(prompt_w) - 16, max_lines=1)
    shown = lines[0] if lines else ""
    draw.text((x + prompt_w, y), shown, font=fonts.mono, fill=theme.terminal_text)
    if show_cursor:
        cx = x + prompt_w + draw.textlength(shown, font=fonts.mono) + 4
        bbox = draw.textbbox((0, 0), "A", font=fonts.mono)
        ch = max(12, bbox[3] - bbox[1])
        draw.rectangle((cx, y + 2, cx + max(6, ch // 2), y + ch + 2), fill=theme.accent_primary)


def _render_outro_scene(
    img: Image.Image,
    script: PromoScript,
    theme: ThemePalette,
    fonts: _FontSet,
    scene_t: float,
) -> None:
    draw = ImageDraw.Draw(img)
    w, h = img.size
    ease = ease_out_cubic(min(1.0, scene_t / 0.35))
    slide_y = int((1.0 - ease) * (h * 0.04))

    title_font = _fit_title_font(draw, script.repo_name, int(w * 0.80), int(min(w, h) * 0.08))
    tw = draw.textlength(script.repo_name, font=title_font)
    draw.text(
        (w / 2 - tw / 2, h * 0.30 + slide_y),
        script.repo_name,
        font=title_font,
        fill=lerp_color(theme.bg_top, theme.text_primary, ease),
    )

    url_lines = wrap_text(draw, script.repo_url, fonts.subtitle, int(w * 0.84), max_lines=1)
    if url_lines:
        uw = draw.textlength(url_lines[0], font=fonts.subtitle)
        draw.text(
            (w / 2 - uw / 2, h * 0.44 + slide_y),
            url_lines[0],
            font=fonts.subtitle,
            fill=lerp_color(theme.bg_top, theme.accent_primary, ease),
        )

    cta_clean = script.cta_text.replace("★", "").strip() or "Star on GitHub"
    _draw_pill(
        draw,
        w / 2,
        h * 0.63 + slide_y,
        cta_clean,
        fonts.card_title,
        bg=theme.accent_primary,
        fg=(255, 255, 255) if theme.name != "dracula" else (20, 21, 33),
        pad_x=max(20, w // 42),
        pad_y=max(10, h // 54),
        with_star=True,
    )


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

    frame_idx = 0
    try:
        for scene_name, count in scene_frames:
            for local_idx in range(count):
                scene_t = local_idx / max(1, count - 1) if count > 1 else 1.0
                global_t = frame_idx / max(1, total_frames - 1)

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

                draw = ImageDraw.Draw(frame)
                _draw_progress_bar(draw, config.width, config.height, global_t, theme)

                if mp4_writer is not None:
                    mp4_writer.append_data(np.asarray(frame))

                if gif_path is not None and (frame_idx % gif_step == 0 or frame_idx == total_frames - 1):
                    small = frame.resize((config.gif_width, gif_height), Image.Resampling.LANCZOS)
                    quantized = small.quantize(colors=128, method=Image.Quantize.FASTOCTREE)
                    gif_frames.append(quantized)

                frame_idx += 1
                if progress_cb is not None:
                    progress_cb(frame_idx, total_frames)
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
