"""Visual theme palettes and cross-platform font loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import ImageFont

from .models import ThemeName

RGB = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class ThemePalette:
    """Color palette used by the frame renderer."""

    name: ThemeName
    bg_top: RGB
    bg_bottom: RGB
    dot_grid: RGB
    card_bg: RGB
    card_border: RGB
    accent_primary: RGB
    accent_secondary: RGB
    text_primary: RGB
    text_muted: RGB
    badge_bg: RGB
    badge_text: RGB
    terminal_bg: RGB
    terminal_header: RGB
    terminal_text: RGB
    terminal_green: RGB


THEMES: dict[ThemeName, ThemePalette] = {
    "carbon": ThemePalette(
        name="carbon",
        bg_top=(13, 17, 23),
        bg_bottom=(18, 25, 38),
        dot_grid=(38, 48, 64),
        card_bg=(22, 27, 34),
        card_border=(48, 54, 61),
        accent_primary=(88, 166, 255),
        accent_secondary=(63, 185, 80),
        text_primary=(240, 246, 252),
        text_muted=(139, 148, 158),
        badge_bg=(24, 48, 78),
        badge_text=(121, 192, 255),
        terminal_bg=(11, 15, 20),
        terminal_header=(28, 33, 40),
        terminal_text=(230, 237, 243),
        terminal_green=(63, 185, 80),
    ),
    "dracula": ThemePalette(
        name="dracula",
        bg_top=(20, 21, 33),
        bg_bottom=(33, 28, 54),
        dot_grid=(56, 52, 82),
        card_bg=(30, 32, 48),
        card_border=(68, 71, 90),
        accent_primary=(189, 147, 249),
        accent_secondary=(80, 250, 123),
        text_primary=(248, 248, 242),
        text_muted=(154, 162, 196),
        badge_bg=(56, 44, 88),
        badge_text=(214, 180, 255),
        terminal_bg=(18, 19, 30),
        terminal_header=(38, 40, 58),
        terminal_text=(248, 248, 242),
        terminal_green=(80, 250, 123),
    ),
    "frost": ThemePalette(
        name="frost",
        bg_top=(246, 248, 250),
        bg_bottom=(232, 238, 246),
        dot_grid=(205, 214, 224),
        card_bg=(255, 255, 255),
        card_border=(208, 215, 222),
        accent_primary=(9, 105, 218),
        accent_secondary=(26, 127, 55),
        text_primary=(31, 35, 40),
        text_muted=(89, 99, 110),
        badge_bg=(221, 244, 255),
        badge_text=(9, 105, 218),
        terminal_bg=(22, 27, 34),
        terminal_header=(36, 41, 47),
        terminal_text=(240, 246, 252),
        terminal_green=(63, 185, 80),
    ),
}


_SANS_BOLD_CANDIDATES = (
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)

_SANS_REGULAR_CANDIDATES = (
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)

_MONO_BOLD_CANDIDATES = (
    r"C:\Windows\Fonts\consolab.ttf",
    r"C:\Windows\Fonts\courbd.ttf",
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
)

_MONO_REGULAR_CANDIDATES = (
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)


def get_theme(name: ThemeName) -> ThemePalette:
    """Return the ThemePalette for a valid theme name."""
    return THEMES.get(name, THEMES["carbon"])


def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp TrueType font across Windows, macOS, and Linux."""
    if mono:
        candidates = _MONO_BOLD_CANDIDATES if bold else _MONO_REGULAR_CANDIDATES
    else:
        candidates = _SANS_BOLD_CANDIDATES if bold else _SANS_REGULAR_CANDIDATES

    for path_str in candidates:
        if Path(path_str).is_file():
            try:
                return ImageFont.truetype(path_str, size=size)
            except OSError:
                continue

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()
