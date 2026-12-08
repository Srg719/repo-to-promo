# repo-to-promo

[![CI](https://img.shields.io/github/actions/workflow/status/Srg719/repo-to-promo/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/Srg719/repo-to-promo/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-3FB950?style=flat-square)](LICENSE)
[![Zero Config](https://img.shields.io/badge/setup-zero--config-58A6FF?style=flat-square)](#quickstart)

**Turn any GitHub repository URL or local project into a 19-second launch promo video (`.mp4`) and README-ready `.gif` with one command.**

![repo-to-promo demo](assets/demo.gif)

---

## Why `repo-to-promo`?

Every developer wants a clean launch video or animated demo at the top of their `README.md`—and nobody wants to spend 2 hours screen-recording and editing timelines.

`repo-to-promo` reads your repository metadata and `README.md`, extracts the hook, top 3 features, and quickstart commands, and renders a crisp 5-scene motion video automatically—**rendered locally with no API keys required** (GitHub URL mode needs an internet connection; optionally enhanced with Gemini AI).

## Features

- **One-Command Generation**: Pass `https://github.com/owner/repo`, `owner/repo`, or a local directory (`.`).
- **5-Scene Motion Storyboard**: Hero Reveal → Hook Spotlight → 3 Feature Cards → Live Typing Terminal → Star CTA.
- **Social-Ready Formats**: Export `16:9` (README / X / YouTube), `1:1` (LinkedIn), or `9:16` (Shorts / Reels).
- **3 Developer Themes**: `carbon` (GitHub Dark), `dracula` (Violet Slate), and `frost` (Clean Light).
- **Zero External Setup**: Uses Python + Pillow + bundled `imageio-ffmpeg`—no manual FFmpeg install or headless browser needed.
- **Optional Gemini AI Polish**: Set `GEMINI_API_KEY` to rewrite raw README bullets into punchy launch copy using `gemini-4-hydrogen`.

---

## Quickstart

Install directly in one command:

```bash
pip install git+https://github.com/Srg719/repo-to-promo.git
repo-to-promo https://github.com/fastapi/fastapi -o ./promo_out
```

Or clone locally for development:

```bash
git clone https://github.com/Srg719/repo-to-promo.git
cd repo-to-promo
pip install -e .
repo-to-promo https://github.com/fastapi/fastapi -o ./promo_out
```

Or run directly on your current local project:

```bash
repo-to-promo . --theme dracula --aspect 16:9
```

> **Note:** If the GitHub API rate limit is hit, `repo-to-promo` falls back to the public repo page automatically; set `GITHUB_TOKEN` for full metadata.

---

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `target` | *(required)* | GitHub URL, `owner/repo`, or local folder path (`.`) |
| `-o`, `--out` | `./promo_out` | Output directory for generated `.mp4` and `.gif` |
| `--name` | `<repo>-promo` | Custom output file stem (e.g. `--name demo`) |
| `--theme` | `carbon` | Color palette: `carbon`, `dracula`, or `frost` |
| `--aspect` | `16:9` | Aspect ratio: `16:9` (1280×720), `1:1` (1080×1080), `9:16` (720×1280) |
| `--format` | `both` | Output format: `both`, `mp4`, or `gif` |
| `--fps` | `24` | MP4 frame rate (1–60) |
| `--no-ai` | `false` | Skip Gemini copy enhancement even if `GEMINI_API_KEY` is set |

---

## Themes

| Theme | Style | Best For |
|---|---|---|
| `carbon` | GitHub Dark (`#0D1117` + Blue/Green) | General developer tools & CLIs |
| `dracula` | Deep Violet Slate (`#141521` + Purple/Mint) | AI, creative, & terminal apps |
| `frost` | Crisp Light (`#F6F8FA` + Cobalt/Emerald) | Light-mode docs & enterprise SDKs |

---

## Optional: AI Copy Enhancement (Gemini)

Want sharper marketing hooks from messy READMEs? Install the optional `ai` extra and set your key:

```bash
pip install -e ".[ai]"
```

In PowerShell:
```powershell
$env:GEMINI_API_KEY = "your-api-key"
repo-to-promo owner/repo
```

If `GEMINI_API_KEY` is not set (or `--no-ai` is passed), `repo-to-promo` automatically uses its fast local heuristic extractor.

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## License

[MIT](LICENSE) © 2026 SRG
