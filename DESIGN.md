# DESIGN.md — repo-to-promo

Closed visual and motion system for every generated `1080p` social MP4 and GitHub README GIF.

## Direction

- **Product**: A zero-config CLI that turns any GitHub repository or local folder into a voiced social launch video (`.mp4`) and a crisp README-ready `.gif`.
- **Character**: Exact, composed, developer-native. Studio console chrome with quiet surfaces and one sharp accent; optional editorial film mode (`anthropic`) with warm ink, serif display type, and a locked hairline horizon.
- **World**: Terminal instruments, release notes, and technical film titles — never SaaS gradients, glowing orbs, or emoji badges.
- **Moments**: (1) The live CLI command bar paired with a real rendered repo preview card in Hero and Pipeline, and (2) the gliding playhead filmstrip in Capabilities and interactive segmented showcase in Showcase.
- **Signature**: Persistent bottom hairline scrubber with `01 Hero`–`06 Get started` chapter label (left) and `tabular-nums` timecode `MM:SS / MM:SS` (right). In `anthropic`, a subtle locked architectural horizontal datum hairline persists across every frame.

## Spacing Grid & Geometry

All layout values sit on a 4px grid (scaled proportionally from the `1920×1080` reference canvas):

| Role | 1080p (`16:9`) | Rule |
|---|---|---|
| Outer horizontal margin | `112px` | Content aligns to one left/right keyline |
| Outer vertical top margin | `80px` | Consistent across scenes 02–05 |
| Footer chrome height | `64px` | `1px` top hairline + gliding `3px` accent progress bar |
| Section header → content | `40px` | Shared vertical rhythm |
| Card padding | `28–32px` | Equal padding on siblings |
| Row gap / item gap | `12–16px` | Inside a group < between groups ≤ padding |

### Nested Radii

| Element | Radius |
|---|---|
| Outer showcase / window | `16px` |
| Card / panel | `12px` |
| Control / input / command bar | `8px` |
| Chip / badge / active segment | `6px` |

Inner radius equals outer radius minus padding, clamped to `>= 4px`.

## Typography (Bundled OFL `.woff2`)

All fonts live in `src/repo_to_promo/fonts/` with their OFL licenses so rendering is identical across Windows, macOS, and Linux.

| Role | Family & File | 1080p Size | Weight |
|---|---|---|---|
| Display headline (sans themes) | `Inter Tight` (`inter-tight-latin-700-normal.woff2`) | `64–76px` | `700` |
| Display headline (`anthropic`) | `Newsreader` (`Newsreader-500-normal.woff2`) | `68–80px` | `500` |
| Section title | `Inter Tight` / `Newsreader` | `40–46px` | `700` / `500` |
| Card / row title | `Inter` (`inter-600-normal.woff2`) | `22–26px` | `600` |
| Subtitle / body | `Inter` (`inter-500-normal.woff2`) | `20–24px` | `500` |
| Small UI label / caption | `Inter` (`inter-500-normal.woff2`) | `16–18px` | `500` |
| Code / terminal / timecode | `JetBrains Mono` (`jetbrains-mono-latin-500-normal.woff2`) | `16–22px` | `500` |

## Themes & Color Tokens

Every theme enforces WCAG `>= 4.5:1` contrast for `text_primary`, `text_secondary`, and `text_muted` against `bg_top` and `card_bg` (verified in `tests/test_pipeline.py`).

### `carbon` (Obsidian Studio — Default)

| Token | RGB | Hex |
|---|---|---|
| `bg_top` / `bg_bottom` | `(10, 11, 14)` | `#0A0B0E` |
| `card_bg` | `(18, 20, 24)` | `#121418` |
| `raised_bg` | `(26, 29, 36)` | `#1A1D24` |
| `card_border` | `(37, 42, 52)` | `#252A34` |
| `accent_primary` | `(79, 156, 249)` | `#4F9CF9` |
| `accent_secondary` | `(63, 185, 80)` | `#3FB950` |
| `text_primary` | `(244, 245, 247)` | `#F4F5F7` |
| `text_secondary` | `(161, 168, 182)` | `#A1A8B6` |
| `text_muted` | `(133, 141, 156)` | `#858D9C` |

### `anthropic` (Warm Editorial Film)

| Token | RGB | Hex |
|---|---|---|
| `bg_top` / `bg_bottom` | `(18, 17, 15)` | `#12110F` |
| `card_bg` | `(27, 25, 22)` | `#1B1916` |
| `raised_bg` | `(38, 35, 30)` | `#26231E` |
| `card_border` | `(51, 46, 40)` | `#332E28` |
| `accent_primary` | `(217, 119, 87)` | `#D97757` |
| `accent_secondary` | `(91, 185, 140)` | `#5BB98C` |
| `text_primary` | `(242, 236, 225)` | `#F2ECE1` |
| `text_secondary` | `(181, 172, 158)` | `#B5AC9E` |
| `text_muted` | `(143, 134, 120)` | `#8F8678` |

Special flags: `display_serif = True`, `film_grain = 0.016`, `locked_horizon = True`.

### `dracula` (Quiet Violet Slate)

| Token | RGB | Hex |
|---|---|---|
| `bg_top` / `bg_bottom` | `(16, 17, 24)` | `#101118` |
| `card_bg` | `(23, 25, 35)` | `#171923` |
| `raised_bg` | `(32, 35, 49)` | `#202331` |
| `card_border` | `(45, 49, 68)` | `#2D3144` |
| `accent_primary` | `(167, 139, 250)` | `#A78BFA` |
| `accent_secondary` | `(74, 222, 128)` | `#4ADE80` |
| `text_primary` | `(244, 244, 248)` | `#F4F4F8` |
| `text_secondary` | `(166, 171, 194)` | `#A6ABC2` |
| `text_muted` | `(136, 142, 166)` | `#888EA6` |

### `frost` (Crisp Paper Light)

| Token | RGB | Hex |
|---|---|---|
| `bg_top` / `bg_bottom` | `(248, 248, 246)` | `#F8F8F6` |
| `card_bg` | `(255, 255, 255)` | `#FFFFFF` |
| `raised_bg` | `(239, 241, 244)` | `#EFF1F4` |
| `card_border` | `(220, 224, 230)` | `#DCE0E6` |
| `accent_primary` | `(29, 99, 237)` | `#1D63ED` |
| `accent_secondary` | `(26, 127, 55)` | `#1A7F37` |
| `text_primary` | `(20, 21, 23)` | `#141517` |
| `text_secondary` | `(77, 83, 94)` | `#4D535E` |
| `text_muted` | `(100, 107, 120)` | `#646B78` |

## Motion Language

- **Curve**: Single easing curve `cubic-bezier(0.22, 1, 0.36, 1)` for all entrances, playheads, progress fills, and transitions.
- **Transitions**: Crisp `0.28s` crossfade with subtle `8–12px` vertical settle between chapters.
- **No idle noise**: Zero floating orbs, zero pulsing buttons, zero glowing halos, zero rainbow gradients.
- **One leading movement per beat**: Typing in Hero → row state progression in Pipeline → gliding playhead in Capabilities → sliding segment tab in Showcase → format/architecture animation in Architecture → clean command lockup in Outro.

## Anti-Slop Copy Rules

- Sentence case on UI labels, chips, and headings (never tracked-caps `FEATURES`).
- No emojis anywhere inside rendered video frames; use 2x-supersampled geometric vector icons.
- No exclamation marks or hype adjectives (`supercharge`, `seamless`, `revolutionary`, `magic`).
- No trailing periods on headlines, chips, labels, or short single-line captions.
- Dynamic font fitting on command bars so install/run commands never truncate with `...`.
- Tabular numerals for timecodes, step indices (`01`–`04`), and metrics.
