"""Tests for repo-to-promo scraping, script extraction, and rendering."""

from __future__ import annotations

import sys
import types
from pathlib import Path

from repo_to_promo.models import RenderConfig, RepoInfo
from repo_to_promo.renderer import render_promo
from repo_to_promo.scraper import (
    _infer_language_from_readme,
    _parse_github_html_meta,
    _parse_github_page_stats,
    load_local_repo,
    parse_github_url,
)
from repo_to_promo.scriptgen import build_heuristic_script, enhance_with_gemini, strip_markdown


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


def test_load_local_repo_reads_project_metadata(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo-tool"\ndescription = "Fast demo builder."\n',
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        "# demo-tool\n\n- Zero Config: Works out of the box.\n\n```bash\npip install demo-tool\ndemo-tool run\n```\n",
        encoding="utf-8",
    )
    (tmp_path / "LICENSE").write_text("MIT", encoding="utf-8")

    info = load_local_repo(tmp_path)
    assert info.name == "demo-tool"
    assert info.description == "Fast demo builder."
    assert info.language == "Python"
    assert info.license_name == "MIT"
    assert "Zero Config" in info.readme_text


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


def test_end_to_end_fast_render_creates_mp4_and_gif(tmp_path: Path) -> None:
    info = RepoInfo(
        owner="srg",
        name="tiny-demo",
        full_name="srg/tiny-demo",
        description="Minimal repo for fast end-to-end rendering verification.",
        stars=42,
        forks=5,
        language="Python",
        license_name="MIT",
        html_url="https://github.com/srg/tiny-demo",
        readme_text="- Fast: Renders in seconds.\n- Clean: Zero external ffmpeg binary needed.\n",
    )
    script = build_heuristic_script(info)
    config = RenderConfig(
        width=320,
        height=180,
        fps=4,
        theme="carbon",
        aspect="16:9",
        output_dir=tmp_path,
        output_format="both",
        gif_width=240,
        file_stem="demo",
    )

    result = render_promo(script, config)
    assert result.mp4_path is not None and result.mp4_path.is_file()
    assert result.gif_path is not None and result.gif_path.is_file()
    assert result.mp4_path.stat().st_size > 1_000
    assert result.gif_path.stat().st_size > 1_000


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
