# repo-to-promo

[![CI](https://img.shields.io/github/actions/workflow/status/Srg719/repo-to-promo/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/Srg719/repo-to-promo/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-3FB950?style=flat-square)](LICENSE)
[![Zero Config](https://img.shields.io/badge/setup-zero--config-58A6FF?style=flat-square)](#quickstart)

**Turn any GitHub repository URL or local project into a voiced 1080p social launch video (`.mp4`) and a crisp GitHub README `.gif` with one command.**

![repo-to-promo demo](assets/demo.gif)

---

## Why `repo-to-promo`?

Every project needs both a fast looping preview at the top of `README.md` and a crisp, narrated video ready for X, LinkedIn, YouTube Shorts, or Reels. Nobody wants to spend two hours recording terminals and editing timelines.

`repo-to-promo` reads your repository metadata, language breakdown, file structure, code examples, and `README.md`, then automatically exports:

- **GitHub README `.gif`**: 2-pass FFmpeg palette-optimised, compact, crisp looping demo.
- **Social `.mp4`**: Full HD `1920×1080` at `30 fps`, H.264 `yuv420p`, with synced neural voiceover (`edge-tts`) and a subtle ducked studio SFX bed (`192 kbps` AAC, `faststart`).

No API keys, no headless browser, and no manual FFmpeg installation required.

## What's New in v0.2.0

- **6-Scene Studio Storyboard**: `01 Hero` → `02 Pipeline` → `03 Capabilities` (gliding playhead filmstrip) → `04 Showcase` (3-tab segmented switcher) → `05 Architecture` (aspect visualizer or language/file map + spec cards) → `06 Get started`.
- **Voiced Social MP4s**: Neural narration synced dynamically to scene durations with a subtle major-ninth studio pad and damped UI ticks (falls back cleanly to SFX-only when offline or with `--no-voice`).
- **4 Designed Themes**: `carbon` (obsidian studio), `anthropic` (warm ink, `Newsreader` serif display, subtle film grain, locked hairline horizon), `dracula` (violet slate), and `frost` (crisp light).
- **Bundled OFL Typography**: Ships `Inter`, `Inter Tight`, `JetBrains Mono`, and `Newsreader` locally inside the package for identical rendering across Windows, macOS, and Linux.
- **2x Anti-Aliased Geometry**: Supersampled rounded containers, nested radii, optically centred badges, and auto-fitted command bars that never truncate install commands.
- **WCAG Contrast Verified**: Every theme enforces `>= 4.5:1` contrast across primary, secondary, and muted text roles (see [DESIGN.md](DESIGN.md)).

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
repo-to-promo . --theme carbon --aspect 16:9
```

Try the editorial `anthropic` theme with a British voiceover:

```bash
repo-to-promo . --theme anthropic --voice uk --out ./promo_out
```

> **Note:** If the GitHub REST API rate limit is hit, `repo-to-promo` falls back to the public repo page automatically; set `GITHUB_TOKEN` for full metadata.

---

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `target` | *(required)* | GitHub URL, `owner/repo`, or local folder path (`.`) |
| `-o`, `--out` | `./promo_out` | Output directory for generated `.mp4` and `.gif` |
| `--name` | `<repo>-promo` | Custom output file stem (e.g. `--name demo`) |
| `--theme` | `carbon` | Colour palette: `carbon`, `anthropic`, `dracula`, or `frost` |
| `--aspect` | `16:9` | Aspect ratio: `16:9` (`1920×1080`), `1:1` (`1080×1080`), `9:16` (`1080×1920`) |
| `--quality` | `1080p` | Resolution preset: `1080p` or `720p` |
| `--format` | `both` | Output format: `both`, `mp4`, or `gif` |
| `--fps` | `30` | MP4 frame rate (1–60) |
| `--voice` | `auto` | Voiceover: `auto`, `uk`, `female`, `none`, or any `edge-tts` voice ID |
| `--no-voice` | `false` | Skip voiceover narration (keeps subtle studio SFX bed) |
| `--no-audio` | `false` | Export a silent MP4 |
| `--no-ai` | `false` | Skip Gemini copy enhancement even if `GEMINI_API_KEY` is set |

---

## Themes

| Theme | Style | Display Font | Best For |
|---|---|---|---|
| `carbon` | Obsidian Studio (`#0A0B0E` + Blue/Green) | `Inter Tight` | General developer tools & CLIs |
| `anthropic` | Warm Editorial Film (`#12110F` + Terracotta/Sage) | `Newsreader` | Research, AI, & launch films |
| `dracula` | Quiet Violet Slate (`#101118` + Violet/Mint) | `Inter Tight` | Creative & terminal apps |
| `frost` | Crisp Paper Light (`#F8F8F6` + Cobalt/Forest) | `Inter Tight` | Light-mode docs & SDKs |

See [DESIGN.md](DESIGN.md) for the complete spacing grid, nested radius scale, colour tokens, and anti-slop rules.

---

## Optional: AI Copy Enhancement (Gemini)

Want sharper headlines, specs, and spoken narration from messy READMEs? Install the optional `ai` extra and set your key:

```bash
pip install -e ".[ai]"
```

In PowerShell:
```powershell
$env:GEMINI_API_KEY = "your-api-key"
repo-to-promo owner/repo
```

If `GEMINI_API_KEY` is not set (or `--no-ai` is passed), `repo-to-promo` uses its deterministic local heuristic extractor.

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest -v
```

## License

[MIT](LICENSE) © 2026 SRG
