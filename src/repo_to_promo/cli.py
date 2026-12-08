"""Command-line interface for repo-to-promo."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from . import __version__
from .models import AspectRatio, OutputFormat, RenderConfig, ThemeName
from .renderer import render_promo
from .scraper import RepoFetchError, fetch_github_repo, load_local_repo, parse_github_url
from .scriptgen import build_heuristic_script, enhance_with_gemini


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="repo-to-promo",
        description="Turn any GitHub repository URL or local folder into a 20s launch MP4 and README GIF.",
    )
    parser.add_argument(
        "target",
        help="GitHub URL (https://github.com/owner/repo), owner/repo shorthand, or local path (e.g. .).",
    )
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=Path("promo_out"),
        help="Output directory for generated assets (default: ./promo_out).",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Optional output filename stem (default: <repo-name>-promo).",
    )
    parser.add_argument(
        "--theme",
        choices=("carbon", "dracula", "frost"),
        default="carbon",
        help="Visual color theme (default: carbon).",
    )
    parser.add_argument(
        "--aspect",
        choices=("16:9", "1:1", "9:16"),
        default="16:9",
        help="Video aspect ratio: 16:9 (README/X), 1:1 (LinkedIn), 9:16 (Shorts/Reels).",
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=("both", "mp4", "gif"),
        default="both",
        help="Output format(s) to generate (default: both).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=24,
        help="Frames per second for MP4 rendering (default: 24).",
    )
    parser.add_argument(
        "--no-ai",
        action="store_true",
        help="Skip Gemini AI copy enhancement even if GEMINI_API_KEY is set.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console()

    if args.fps < 1 or args.fps > 60:
        console.print("[red]Error:[/red] --fps must be between 1 and 60.")
        return 2

    target_str = str(args.target).strip()
    local_candidate = Path(target_str)

    try:
        if local_candidate.exists() and local_candidate.is_dir():
            console.print(f"[cyan]Scanning local repository:[/cyan] {local_candidate.resolve()}")
            repo_info = load_local_repo(local_candidate)
        else:
            parsed = parse_github_url(target_str)
            if parsed is None:
                console.print(
                    f"[red]Error:[/red] '{target_str}' is neither an existing directory nor a valid GitHub repo."
                )
                return 2
            owner, repo = parsed
            console.print(f"[cyan]Fetching GitHub repository:[/cyan] {owner}/{repo}")
            repo_info = fetch_github_repo(owner, repo, token=os.environ.get("GITHUB_TOKEN"))
    except RepoFetchError as exc:
        console.print(f"[red]Fetch failed:[/red] {exc}")
        return 1

    script = build_heuristic_script(repo_info)
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key and not args.no_ai:
        console.print("[magenta]Enhancing script with Gemini 4 Hydrogen...[/magenta]")
        script = enhance_with_gemini(repo_info, script, gemini_key)
    else:
        console.print("[dim]Using zero-config heuristic script extraction.[/dim]")

    theme: ThemeName = args.theme
    aspect: AspectRatio = args.aspect
    output_format: OutputFormat = args.output_format

    config = RenderConfig.from_aspect(
        aspect=aspect,
        theme=theme,
        output_dir=args.out,
        output_format=output_format,
        fps=args.fps,
        file_stem=args.name,
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total} frames"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(f"Rendering {aspect} ({theme})", total=100)

        def on_frame(done: int, total: int) -> None:
            progress.update(task_id, total=total, completed=done)

        result = render_promo(script, config, progress_cb=on_frame)

    lines = [f"[bold green]Done![/bold green] Rendered {result.total_frames} frames ({result.duration_sec:.1f}s)."]
    if result.mp4_path and result.mp4_path.exists():
        mb = result.mp4_path.stat().st_size / (1024 * 1024)
        lines.append(f"  MP4: [cyan]{result.mp4_path}[/cyan] ({mb:.2f} MB)")
    if result.gif_path and result.gif_path.exists():
        mb = result.gif_path.stat().st_size / (1024 * 1024)
        lines.append(f"  GIF: [cyan]{result.gif_path}[/cyan] ({mb:.2f} MB)")

    console.print(Panel("\n".join(lines), title="repo-to-promo", border_style="green"))

    if result.gif_path:
        try:
            rel_gif = Path(os.path.relpath(result.gif_path, Path.cwd())).as_posix()
        except ValueError:
            rel_gif = result.gif_path.name
        console.print("[bold]Paste this at the top of your README.md:[/bold]")
        console.print(f"![{script.repo_name} demo]({rel_gif})", markup=False)

    return 0


if __name__ == "__main__":
    sys.exit(main())
