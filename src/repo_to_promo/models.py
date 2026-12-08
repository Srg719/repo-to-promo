"""Data models for repo-to-promo."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ThemeName = Literal["carbon", "dracula", "frost"]
AspectRatio = Literal["16:9", "1:1", "9:16"]
OutputFormat = Literal["both", "mp4", "gif"]

ASPECT_DIMENSIONS: dict[AspectRatio, tuple[int, int]] = {
    "16:9": (1280, 720),
    "1:1": (1080, 1080),
    "9:16": (720, 1280),
}


@dataclass(slots=True)
class RepoInfo:
    """Normalized metadata and README content for a repository."""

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


@dataclass(slots=True)
class PromoScript:
    """Structured storyboard data rendered into the promo video."""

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


@dataclass(slots=True)
class RenderConfig:
    """Configuration for video and GIF rendering."""

    width: int = 1280
    height: int = 720
    fps: int = 24
    theme: ThemeName = "carbon"
    aspect: AspectRatio = "16:9"
    output_dir: Path = Path("promo_out")
    output_format: OutputFormat = "both"
    gif_width: int = 720
    file_stem: str | None = None

    @classmethod
    def from_aspect(
        cls,
        aspect: AspectRatio = "16:9",
        theme: ThemeName = "carbon",
        output_dir: Path = Path("promo_out"),
        output_format: OutputFormat = "both",
        fps: int = 24,
        gif_width: int = 720,
        file_stem: str | None = None,
    ) -> "RenderConfig":
        """Create a RenderConfig with dimensions matching the chosen aspect ratio."""
        width, height = ASPECT_DIMENSIONS[aspect]
        return cls(
            width=width,
            height=height,
            fps=fps,
            theme=theme,
            aspect=aspect,
            output_dir=output_dir,
            output_format=output_format,
            gif_width=min(gif_width, width),
            file_stem=file_stem,
        )
