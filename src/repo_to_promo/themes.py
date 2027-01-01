"""Closed visual theme palettes, contrast helpers, and bundled OFL font loading."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

from .models import ThemeName

RGB = tuple[int, int, int]

_FONTS_DIR = Path(__file__).resolve().parent / "fonts"


@dataclass(frozen=True, slots=True)
class ThemePalette:
    """Quiet neutral-ramp color palette matching DESIGN.md."""

    name: ThemeName
    bg_top: RGB
    bg_bottom: RGB
    dot_grid: RGB
    card_bg: RGB
    raised_bg: RGB
    card_border: RGB
    accent_primary: RGB
    accent_secondary: RGB
    text_primary: RGB
    text_secondary: RGB
    text_muted: RGB
    badge_bg: RGB
    badge_text: RGB
    terminal_bg: RGB
    terminal_header: RGB
    terminal_text: RGB
    terminal_green: RGB
    cta_bg: RGB
    cta_text: RGB
    display_serif: bool = False
    film_grain: float = 0.0
    locked_horizon: bool = False


THEMES: dict[ThemeName, ThemePalette] = {
    "carbon": ThemePalette(
        name="carbon",
        bg_top=(10, 11, 14),
        bg_bottom=(10, 11, 14),
        dot_grid=(22, 25, 31),
        card_bg=(18, 20, 24),
        raised_bg=(26, 29, 36),
        card_border=(37, 42, 52),
        accent_primary=(79, 156, 249),
        accent_secondary=(63, 185, 80),
        text_primary=(244, 245, 247),
        text_secondary=(161, 168, 182),
        text_muted=(133, 141, 156),
        badge_bg=(22, 25, 31),
        badge_text=(161, 168, 182),
        terminal_bg=(13, 15, 19),
        terminal_header=(20, 23, 29),
        terminal_text=(238, 241, 246),
        terminal_green=(63, 185, 80),
        cta_bg=(244, 245, 247),
        cta_text=(10, 11, 14),
    ),
    "anthropic": ThemePalette(
        name="anthropic",
        bg_top=(18, 17, 15),
        bg_bottom=(18, 17, 15),
        dot_grid=(34, 31, 27),
        card_bg=(27, 25, 22),
        raised_bg=(38, 35, 30),
        card_border=(51, 46, 40),
        accent_primary=(217, 119, 87),
        accent_secondary=(91, 185, 140),
        text_primary=(242, 236, 225),
        text_secondary=(181, 172, 158),
        text_muted=(143, 134, 120),
        badge_bg=(32, 29, 25),
        badge_text=(181, 172, 158),
        terminal_bg=(22, 20, 18),
        terminal_header=(30, 28, 24),
        terminal_text=(240, 234, 224),
        terminal_green=(91, 185, 140),
        cta_bg=(242, 236, 225),
        cta_text=(18, 17, 15),
        display_serif=True,
        film_grain=0.016,
        locked_horizon=True,
    ),
    "dracula": ThemePalette(
        name="dracula",
        bg_top=(16, 17, 24),
        bg_bottom=(16, 17, 24),
        dot_grid=(30, 32, 44),
        card_bg=(23, 25, 35),
        raised_bg=(32, 35, 49),
        card_border=(45, 49, 68),
        accent_primary=(167, 139, 250),
        accent_secondary=(74, 222, 128),
        text_primary=(244, 244, 248),
        text_secondary=(166, 171, 194),
        text_muted=(136, 142, 166),
        badge_bg=(28, 30, 42),
        badge_text=(166, 171, 194),
        terminal_bg=(18, 20, 28),
        terminal_header=(26, 28, 39),
        terminal_text=(240, 242, 248),
        terminal_green=(74, 222, 128),
        cta_bg=(244, 244, 248),
        cta_text=(16, 17, 24),
    ),
    "frost": ThemePalette(
        name="frost",
        bg_top=(248, 248, 246),
        bg_bottom=(248, 248, 246),
        dot_grid=(225, 228, 234),
        card_bg=(255, 255, 255),
        raised_bg=(239, 241, 244),
        card_border=(220, 224, 230),
        accent_primary=(29, 99, 237),
        accent_secondary=(26, 127, 55),
        text_primary=(20, 21, 23),
        text_secondary=(77, 83, 94),
        text_muted=(100, 107, 120),
        badge_bg=(239, 241, 244),
        badge_text=(77, 83, 94),
        terminal_bg=(18, 20, 24),
        terminal_header=(27, 30, 36),
        terminal_text=(240, 243, 247),
        terminal_green=(63, 185, 80),
        cta_bg=(20, 21, 23),
        cta_text=(255, 255, 255),
    ),
}


def _relative_luminance(rgb: RGB) -> float:
    channels: list[float] = []
    for c in rgb:
        s = c / 255.0
        channels.append(s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def contrast_ratio(fg: RGB, bg: RGB) -> float:
    """Compute WCAG 2.x contrast ratio between two RGB colors."""
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


_DISPLAY_CANDIDATES = (
    str(_FONTS_DIR / "inter-tight-latin-700-normal.woff2"),
    str(_FONTS_DIR / "inter-700-normal.woff2"),
    r"C:\Windows\Fonts\segoeuib.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

_SERIF_CANDIDATES = (
    str(_FONTS_DIR / "Newsreader-500-normal.woff2"),
    r"C:\Windows\Fonts\georgia.ttf",
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
)

_SANS_BOLD_CANDIDATES = (
    str(_FONTS_DIR / "inter-600-normal.woff2"),
    str(_FONTS_DIR / "inter-700-normal.woff2"),
    r"C:\Windows\Fonts\segoeuisb.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

_SANS_REGULAR_CANDIDATES = (
    str(_FONTS_DIR / "inter-500-normal.woff2"),
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)

_MONO_BOLD_CANDIDATES = (
    str(_FONTS_DIR / "jetbrains-mono-latin-500-normal.woff2"),
    r"C:\Windows\Fonts\consolab.ttf",
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
)

_MONO_REGULAR_CANDIDATES = (
    str(_FONTS_DIR / "jetbrains-mono-latin-500-normal.woff2"),
    r"C:\Windows\Fonts\consola.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)


def get_theme(name: ThemeName) -> ThemePalette:
    """Return the ThemePalette for a valid theme name."""
    return THEMES.get(name, THEMES["carbon"])


@lru_cache(maxsize=128)
def load_font(
    size: int,
    bold: bool = False,
    mono: bool = False,
    display: bool = False,
    serif: bool = False,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a bundled OFL font (with OS fallback), cached by role and pixel size."""
    px = max(8, int(size))
    if serif:
        candidates = _SERIF_CANDIDATES
    elif display:
        candidates = _DISPLAY_CANDIDATES
    elif mono:
        candidates = _MONO_BOLD_CANDIDATES if bold else _MONO_REGULAR_CANDIDATES
    else:
        candidates = _SANS_BOLD_CANDIDATES if bold else _SANS_REGULAR_CANDIDATES

    for path_str in candidates:
        if Path(path_str).is_file():
            try:
                return ImageFont.truetype(path_str, size=px)
            except OSError:
                continue

    try:
        return ImageFont.load_default(size=px)
    except TypeError:
        return ImageFont.load_default()
