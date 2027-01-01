"""Data models for repo-to-promo."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ThemeName = Literal["carbon", "anthropic", "dracula", "frost"]
AspectRatio = Literal["16:9", "1:1", "9:16"]
OutputFormat = Literal["both", "mp4", "gif"]
QualityPreset = Literal["1080p", "720p"]

ASPECT_DIMENSIONS: dict[AspectRatio, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "9:16": (1080, 1920),
}

ASPECT_DIMENSIONS_720P: dict[AspectRatio, tuple[int, int]] = {
    "16:9": (1280, 720),
    "1:1": (720, 720),
    "9:16": (720, 1280),
}


@dataclass(slots=True)
class RepoInfo:
    """Normalized metadata, code context, and README content for a repository."""

    owner: str
    name: str
    full_name: str
    description: str = ""
    stars: int = 0
    forks: int = 0
    language: str = "Python"
    license_name: str = "MIT"
    topics: list[str] = field(default_factory=list)
    homepage: str = ""
    html_url: str = ""
    readme_text: str = ""
    version: str = ""
    runtime_hint: str = ""
    code_snippet: str = ""
    code_lang: str = ""
    repo_files: list[str] = field(default_factory=list)
    languages: dict[str, float] = field(default_factory=dict)
    icon_path: Path | None = None


@dataclass(slots=True)
class PromoScript:
    """Structured 6-scene storyboard and voiceover data rendered into MP4 + GIF."""

    repo_name: str
    full_name: str
    tagline: str
    hook: str
    features: list[tuple[str, str]]
    install_cmd: str
    run_cmd: str
    terminal_output: list[str]
    cta_text: str
    repo_url: str
    stats: dict[str, str] = field(default_factory=dict)
    version: str = ""
    headline: str = ""
    subtitle: str = ""
    meta_chips: list[str] = field(default_factory=list)
    pipeline_steps: list[tuple[str, str]] = field(default_factory=list)
    storyboard_items: list[tuple[str, str, str]] = field(default_factory=list)
    showcase_tabs: list[tuple[str, str, list[str]]] = field(default_factory=list)
    spec_cards: list[tuple[str, str, str]] = field(default_factory=list)
    code_snippet: list[str] = field(default_factory=list)
    code_lang: str = ""
    repo_files: list[str] = field(default_factory=list)
    languages: dict[str, float] = field(default_factory=dict)
    narration: list[str] = field(default_factory=list)
    icon_path: Path | None = None


@dataclass(slots=True)
class RenderConfig:
    """Configuration for voiced MP4 and GitHub GIF rendering."""

    width: int = 1920
    height: int = 1080
    fps: int = 30
    theme: ThemeName = "carbon"
    aspect: AspectRatio = "16:9"
    output_dir: Path = Path("promo_out")
    output_format: OutputFormat = "both"
    gif_width: int = 720
    gif_fps: int = 12
    enable_audio: bool = True
    voice: str | None = "auto"
    file_stem: str | None = None

    @classmethod
    def from_aspect(
        cls,
        aspect: AspectRatio = "16:9",
        theme: ThemeName = "carbon",
        output_dir: Path = Path("promo_out"),
        output_format: OutputFormat = "both",
        fps: int = 30,
        quality: QualityPreset = "1080p",
        gif_width: int = 720,
        gif_fps: int = 12,
        enable_audio: bool = True,
        voice: str | None = "auto",
        file_stem: str | None = None,
    ) -> "RenderConfig":
        """Create a RenderConfig matching the chosen aspect ratio and quality tier."""
        table = ASPECT_DIMENSIONS_720P if quality == "720p" else ASPECT_DIMENSIONS
        width, height = table[aspect]
        return cls(
            width=width,
            height=height,
            fps=fps,
            theme=theme,
            aspect=aspect,
            output_dir=output_dir,
            output_format=output_format,
            gif_width=min(gif_width, width),
            gif_fps=max(4, min(20, gif_fps)),
            enable_audio=enable_audio,
            voice=voice,
            file_stem=file_stem,
        )
