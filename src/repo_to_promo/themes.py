"""Visual theme palettes and cross-platform font loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import ImageFont

from .models import ThemeName

RGB = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class ThemePalette:
    """Quiet neutral-ramp color palette used by the frame renderer."""

    name: ThemeName
    bg_top: RGB
    bg_bottom: RGB
    dot_grid: RGB
    card_bg: RGB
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


THEMES: dict[ThemeName, ThemePalette] = {
    "carbon": ThemePalette(
        name="carbon",
        bg_top=(12, 13, 15),
        bg_bottom=(12, 13, 15),
        dot_grid=(26, 29, 34),
        card_bg=(20, 22, 25),
        card_border=(38, 42, 49),
        accent_primary=(79, 156, 249),
        accent_secondary=(63, 185, 80),
        text_primary=(242, 244, 247),
        text_secondary=(154, 162, 174),
        text_muted=(102, 110, 122),
        badge_bg=(24, 28, 34),
        badge_text=(154, 162, 174),
        terminal_bg=(16, 18, 21),
        terminal_header=(24, 27, 32),
        terminal_text=(235, 239, 245),
        terminal_green=(63, 185, 80),
        cta_bg=(242, 244, 247),
        cta_text=(12, 13, 15),
    ),
    "dracula": ThemePalette(
        name="dracula",
        bg_top=(17, 18, 23),
        bg_bottom=(17, 18, 23),
        dot_grid=(31, 34, 44),
        card_bg=(24, 26, 34),
        card_border=(39, 42, 54),
        accent_primary=(167, 139, 250),
        accent_secondary=(74, 222, 128),
        text_primary=(244, 244, 248),
        text_secondary=(158, 163, 184),
        text_muted=(104, 109, 130),
        badge_bg=(28, 31, 41),
        badge_text=(158, 163, 184),
        terminal_bg=(20, 22, 29),
        terminal_header=(29, 32, 42),
        terminal_text=(240, 242, 248),
        terminal_green=(74, 222, 128),
        cta_bg=(244, 244, 248),
        cta_text=(17, 18, 23),
    ),
    "frost": ThemePalette(
        name="frost",
        bg_top=(247, 247, 245),
        bg_bottom=(247, 247, 245),
        dot_grid=(226, 228, 232),
        card_bg=(255, 255, 255),
        card_border=(226, 228, 232),
        accent_primary=(29, 99, 237),
        accent_secondary=(26, 127, 55),
        text_primary=(20, 21, 23),
        text_secondary=(87, 91, 99),
        text_muted=(133, 138, 148),
        badge_bg=(238, 240, 243),
        badge_text=(87, 91, 99),
        terminal_bg=(20, 22, 26),
        terminal_header=(30, 33, 39),
        terminal_text=(240, 243, 247),
        terminal_green=(63, 185, 80),
        cta_bg=(20, 21, 23),
        cta_text=(255, 255, 255),
    ),
}


_SANS_BOLD_CANDIDATES = (
    r"C:\Windows\Fonts\segoeuisb.ttf",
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
