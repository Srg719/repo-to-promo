"""Tests for repo-to-promo v0.2.0 scraping, script/narration, design tokens, audio, and rendering."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from repo_to_promo.audio import (
    SAMPLE_RATE,
    compute_scene_durations,
    mix_studio_audio,
    mux_audio_into_mp4,
    resolve_voice,
)
from repo_to_promo.models import ASPECT_DIMENSIONS, RenderConfig, RepoInfo
from repo_to_promo.renderer import SCENE_DURATIONS, render_promo
from repo_to_promo.scraper import (
    _extract_code_snippet,
    _infer_language_from_readme,
    _parse_github_html_meta,
    _parse_github_page_stats,
    load_local_repo,
    parse_github_url,
)
from repo_to_promo.scriptgen import (
    build_heuristic_script,
    enhance_with_gemini,
    sanitize_copy,
    strip_markdown,
)
from repo_to_promo.themes import THEMES, contrast_ratio, load_font


def test_parse_github_url_variants() -> None:
    assert parse_github_url("https://github.com/torvalds/linux") == ("torvalds", "linux")
    assert parse_github_url("https://github.com/astral-sh/uv.git") == ("astral-sh", "uv")
    assert parse_github_url("https://github.com/fastapi/fastapi/") == ("fastapi", "fastapi")
    assert parse_github_url("github.com/pallets/flask") == ("pallets", "flask")
    assert parse_github_url("git@github.com:Textualize/rich.git") == ("Textualize", "rich")
    assert parse_github_url("encode/httpx") == ("encode", "httpx")

    assert parse_github_url(".") is None
    assert parse_github_url("./local-dir") is None
    assert parse_github_url(r"C:\dev\sample-repo") is None
    assert parse_github_url("https://gitlab.com/org/repo") is None
    assert parse_github_url("not-a-repo") is None


def test_load_local_repo_reads_rich_metadata(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo-tool"\nversion = "1.2.3"\n'
        'requires-python = ">=3.11"\ndescription = "Fast demo builder."\n',
        encoding="utf-8",
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "icon.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (tmp_path / "README.md").write_text(
        "# demo-tool\n\n"
        "- Zero Config: Works out of the box.\n\n"
        "```python\nfrom demo_tool import run\nprint(run())\n```\n\n"
        "```bash\npip install demo-tool\ndemo-tool run\n```\n",
        encoding="utf-8",
    )
    (tmp_path / "LICENSE").write_text("MIT", encoding="utf-8")

    info = load_local_repo(tmp_path)
    assert info.name == "demo-tool"
    assert info.version == "v1.2.3"
    assert info.runtime_hint == "Python 3.11+"
    assert info.description == "Fast demo builder."
    assert info.language == "Python"
    assert info.license_name == "MIT"
    assert info.icon_path is not None and info.icon_path.name == "icon.png"
    assert "src/" in info.repo_files
    assert "Python" in info.languages
    assert info.code_lang == "Python"
    assert "from demo_tool import run" in info.code_snippet


def test_extract_code_snippet_skips_shell_blocks() -> None:
    readme = "```bash\npip install x\n```\n```typescript\nexport function hi() {\n  return 1;\n}\n```\n"
    snippet, lang = _extract_code_snippet(readme)
    assert lang == "TypeScript"
    assert "export function hi" in snippet


def test_build_heuristic_script_extracts_features_and_commands() -> None:
    readme = """
# awesome-cli

[![CI](https://img.shields.io/badge/ci-passing-green)](https://example.com)

Ship clean developer demos in seconds.

## Features
- **Instant Parsing**: Reads any README or local repo automatically.
- **Smooth Motion**: Crisp 60fps-style eased transitions and terminal typing.
- **Social Ready**: Exports 16:9, 1:1, and 9:16 MP4 + GIF files.

## Quickstart
```bash
pip install awesome-cli
awesome-cli https://github.com/owner/repo
```
"""
    info = RepoInfo(
        owner="srg",
        name="awesome-cli",
        full_name="srg/awesome-cli",
        description="Turn GitHub repos into launch videos.",
        stars=1420,
        forks=89,
        language="Python",
        runtime_hint="Python 3.10+",
        license_name="MIT",
        html_url="https://github.com/srg/awesome-cli",
        readme_text=readme,
    )

    script = build_heuristic_script(info)
    assert script.repo_name == "awesome-cli"
    assert "Turn GitHub repos" in script.tagline
    assert len(script.features) == 3
    assert script.features[0][0] == "Instant Parsing"
    assert script.install_cmd == "pip install awesome-cli"
    assert script.run_cmd == "awesome-cli https://github.com/owner/repo"
    assert script.stats["stars"] == "★ 1.4k"
    assert len(script.pipeline_steps) == 4
    assert len(script.storyboard_items) == 4
    assert len(script.showcase_tabs) == 3
    assert len(script.spec_cards) == 3
    assert len(script.narration) == 6
    assert len(script.meta_chips) == 3


def test_sanitize_copy_removes_emojis_bangs_and_hype() -> None:
    cleaned = sanitize_copy("🚀 Supercharge your seamless workflow!!", strip_trailing_period=True)
    assert "🚀" not in cleaned
    assert "!" not in cleaned
    assert "supercharge" not in cleaned.lower()
    assert "seamless" not in cleaned.lower()


def test_all_themes_pass_wcag_aa_contrast() -> None:
    for name, theme in THEMES.items():
        for fg_role in ("text_primary", "text_secondary", "text_muted"):
            fg = getattr(theme, fg_role)
            for bg_role in ("bg_top", "card_bg"):
                bg = getattr(theme, bg_role)
                ratio = contrast_ratio(fg, bg)
                assert ratio >= 4.5, f"{name}: {fg_role} on {bg_role} contrast {ratio:.2f} < 4.5"


def test_bundled_fonts_load_properly() -> None:
    assert "Inter Tight" in load_font(48, display=True).getname()[0]
    assert "Newsreader" in load_font(48, serif=True).getname()[0]
    assert "JetBrains Mono" in load_font(20, mono=True).getname()[0]
    assert "Inter" in load_font(24, bold=True).getname()[0]


def test_audio_voice_aliases_and_mixing(tmp_path: Path) -> None:
    assert resolve_voice(None) is None
    assert resolve_voice("none") is None
    assert resolve_voice("uk") == "en-GB-RyanNeural"
    assert resolve_voice("auto") == "en-US-AndrewMultilingualNeural"

    fake_clip = np.sin(np.linspace(0, 440 * 2 * np.pi * 2.0, SAMPLE_RATE * 2, dtype=np.float32)) * 0.4
    clips = [fake_clip] * len(SCENE_DURATIONS)
    durs = compute_scene_durations(clips, SCENE_DURATIONS)
    assert len(durs) == 6
    assert all(sec >= base for (_, sec), (_, base) in zip(durs, SCENE_DURATIONS))

    short_durs = [("hero", 0.6), ("pipeline", 0.6), ("storyboard", 0.6), ("showcase", 0.6), ("architecture", 0.6), ("outro", 0.6)]
    pcm = mix_studio_audio(short_durs, voice_clips=None)
    assert pcm.ndim == 2 and pcm.shape[1] == 2
    assert pcm.dtype == np.int16
    assert int(np.max(np.abs(pcm))) > 100


def test_end_to_end_render_with_audio_mux(tmp_path: Path) -> None:
    info = RepoInfo(
        owner="srg",
        name="tiny-demo",
        full_name="srg/tiny-demo",
        description="Minimal repo for fast end-to-end rendering verification.",
        stars=42,
        forks=5,
        language="Python",
        runtime_hint="Python 3.10+",
        license_name="MIT",
        html_url="https://github.com/srg/tiny-demo",
        readme_text="- Fast: Renders in seconds.\n- Clean: Zero external ffmpeg binary needed.\n",
    )
    script = build_heuristic_script(info)
    config = RenderConfig(
        width=480,
        height=270,
        fps=4,
        theme="carbon",
        aspect="16:9",
        output_dir=tmp_path,
        output_format="both",
        gif_width=320,
        gif_fps=6,
        enable_audio=True,
        voice=None,  # offline deterministic SFX test
        file_stem="demo",
    )

    result = render_promo(script, config)
    assert result.mp4_path is not None and result.mp4_path.is_file()
    assert result.gif_path is not None and result.gif_path.is_file()
    assert result.mp4_path.stat().st_size > 1_000
    assert result.gif_path.stat().st_size > 1_000

    # Verify muxed audio stream is present inside the MP4
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    probe = subprocess.run([ffmpeg, "-i", str(result.mp4_path)], capture_output=True, text=True, check=False)
    assert "Audio: aac" in probe.stderr


def test_render_anthropic_and_portrait_smoke(tmp_path: Path) -> None:
    assert ASPECT_DIMENSIONS["16:9"] == (1920, 1080)
    assert ASPECT_DIMENSIONS["9:16"] == (1080, 1920)
    info = RepoInfo(
        owner="srg",
        name="calm-film",
        full_name="srg/calm-film",
        description="Editorial launch video generator.",
        language="Python",
        license_name="MIT",
        html_url="https://github.com/srg/calm-film",
    )
    script = build_heuristic_script(info)
    cfg = RenderConfig(
        width=270,
        height=480,
        fps=2,
        theme="anthropic",
        aspect="9:16",
        output_dir=tmp_path,
        output_format="mp4",
        enable_audio=False,
        voice=None,
        file_stem="vertical",
    )
    res = render_promo(script, cfg)
    assert res.mp4_path is not None and res.mp4_path.is_file()


def test_render_sanitizes_path_traversal_stem(tmp_path: Path) -> None:
    info = RepoInfo(
        owner="srg",
        name="safe-repo",
        full_name="srg/safe-repo",
        description="Sanitization verification.",
        html_url="https://github.com/srg/safe-repo",
    )
    script = build_heuristic_script(info)
    config = RenderConfig(
        width=160,
        height=96,
        fps=1,
        theme="carbon",
        aspect="16:9",
        output_dir=tmp_path,
        output_format="gif",
        gif_width=120,
        gif_fps=4,
        enable_audio=False,
        voice=None,
        file_stem="../../escape/bad:name",
    )

    result = render_promo(script, config)
    assert result.gif_path is not None and result.gif_path.is_file()
    assert result.gif_path.parent.resolve() == tmp_path.resolve()
    assert result.gif_path.name == "bad-name.gif"


def test_parse_github_html_meta_extracts_description() -> None:
    sample_html = """
    <html><head>
    <meta name="description" content="FastAPI framework, high performance, easy to learn - fastapi/fastapi">
    </head><body>
    <span itemprop="programmingLanguage">Python</span>
    </body></html>
    """
    desc, lang = _parse_github_html_meta(sample_html, "fastapi", "fastapi")
    assert desc == "FastAPI framework, high performance, easy to learn"
    assert lang == "Python"


def test_hook_skips_label_and_colon_paragraphs() -> None:
    readme = """
# acme

Documentation: https://x.dev

The key features are:

Acme is a modern toolkit for building fast reliable command line apps in Python.
"""
    info = RepoInfo(
        owner="srg",
        name="acme",
        full_name="srg/acme",
        description="CLI toolkit.",
        language="Python",
        html_url="https://github.com/srg/acme",
        readme_text=readme,
    )
    script = build_heuristic_script(info)
    assert script.hook.startswith("Acme is a modern")


def test_console_block_ignores_output_lines() -> None:
    readme = """
```console
$ pip install "acme[all]"
---> 100%
$ acme dev main.py
INFO: started
```
"""
    info = RepoInfo(
        owner="srg",
        name="acme",
        full_name="srg/acme",
        language="Python",
        html_url="https://github.com/srg/acme",
        readme_text=readme,
    )
    script = build_heuristic_script(info)
    assert script.install_cmd == 'pip install "acme[all]"'
    assert script.run_cmd == "acme dev main.py"


def test_strip_markdown_removes_footnote_asterisks() -> None:
    assert strip_markdown("Increase speed by 200%. *") == "Increase speed by 200%."
    assert strip_markdown("Works with *fast* parsing **always** **") == "Works with fast parsing always"


def test_parse_github_page_stats() -> None:
    html_snippet = (
        '"website":"https://fastapi.tiangolo.com/",'
        '"topics":[{"name":"api"},{"name":"python"}],'
        '"stargazerCount":105370,"forksCount":10387,'
        '"license":{"spdxId":"MIT","name":"MIT License"}'
    )
    stats = _parse_github_page_stats(html_snippet)
    assert stats["stars"] == 105370
    assert stats["forks"] == 10387
    assert stats["license"] == "MIT"
    assert stats["topics"] == ["api", "python"]
    assert stats["homepage"] == "https://fastapi.tiangolo.com/"


def test_infer_language_from_readme() -> None:
    py_readme = "```bash\npip install mytool\n```"
    js_readme = "```bash\nnpm install mytool\n```"
    assert _infer_language_from_readme(py_readme) == "Python"
    assert _infer_language_from_readme(js_readme) == "JavaScript"


def test_enhance_with_gemini_parses_mocked_response(monkeypatch) -> None:
    info = RepoInfo(
        owner="srg",
        name="acme",
        full_name="srg/acme",
        description="CLI toolkit.",
        language="Python",
        html_url="https://github.com/srg/acme",
        readme_text="# acme\n\nFast toolkit.",
    )
    base = build_heuristic_script(info)

    payload = """```json
{
  "tagline": "Zero-noise CLI builder for Python",
  "hook": "Build production terminal workflows in minutes without boilerplate.",
  "features": [
    {"title": "Typed Commands", "detail": "Generate flags directly from Python type hints."},
    {"title": "Rich Output", "detail": "Built-in progress bars and crisp tables."},
    {"title": "Fast Startup", "detail": "Sub-50ms import time on cold runs."}
  ],
  "install_cmd": "pip install acme",
  "run_cmd": "acme run",
  "terminal_output": ["✓ Installed acme", "✓ acme started", "✓ Ready"]
}
```"""

    def make_fake_google(response_text: str):
        class FakeInteractions:
            def create(self, **kwargs):
                return types.SimpleNamespace(output_text=response_text)

        class FakeClient:
            def __init__(self, api_key: str):
                self.api_key = api_key
                self.interactions = FakeInteractions()

        fake_genai = types.ModuleType("google.genai")
        fake_genai.Client = FakeClient  # type: ignore[attr-defined]
        fake_google = types.ModuleType("google")
        fake_google.genai = fake_genai  # type: ignore[attr-defined]
        return fake_google, fake_genai

    fake_google, fake_genai = make_fake_google(payload)
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    enhanced = enhance_with_gemini(info, base, api_key="dummy-test-key")
    assert enhanced.tagline == "Zero-noise CLI builder for Python"
    assert enhanced.features[0][0] == "Typed Commands"
    assert enhanced.run_cmd == "acme run"

    fake_google_bad, fake_genai_bad = make_fake_google("not valid json {{{")
    monkeypatch.setitem(sys.modules, "google", fake_google_bad)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_bad)

    fallback = enhance_with_gemini(info, base, api_key="dummy-test-key")
    assert fallback.tagline == base.tagline
    assert fallback.features == base.features
