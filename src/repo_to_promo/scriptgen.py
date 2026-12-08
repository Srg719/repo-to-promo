"""Generate promo video scripts heuristically or via Gemini AI."""

from __future__ import annotations

import json
import re
from typing import Iterable

from .models import PromoScript, RepoInfo

_IGNORED_HEADINGS = {
    "installation",
    "install",
    "usage",
    "quickstart",
    "quick start",
    "getting started",
    "license",
    "contributing",
    "contributors",
    "acknowledgements",
    "acknowledgments",
    "table of contents",
    "requirements",
    "changelog",
    "credits",
    "faq",
    "roadmap",
    "support",
    "badges",
    "demo",
}

_INSTALL_PREFIXES = (
    "pip install",
    "pipx install",
    "uv add",
    "uv tool install",
    "uv pip install",
    "npm install",
    "npm i ",
    "pnpm add",
    "yarn add",
    "bun add",
    "cargo install",
    "brew install",
    "go install",
    "git clone",
)


def strip_markdown(text: str) -> str:
    """Clean badges, HTML tags, images, and markdown links from text."""
    cleaned = re.sub(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)", "", text)
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", cleaned)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__([^_]+)__", r"\1", cleaned)
    cleaned = re.sub(r"\*([^*\s][^*]*?)\*", r"\1", cleaned)
    cleaned = re.sub(r"\s\*+(?=\s|$)", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _truncate(text: str, max_len: int) -> str:
    text = text.strip()
    if len(text) <= max_len:
        return text
    cut = text[: max_len - 3].rsplit(" ", 1)[0].strip()
    if len(cut) >= int(max_len * 0.5):
        return f"{cut}..."
    return f"{text[: max_len - 3].rstrip()}..."


def _format_count(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k"
    return str(count)


def _extract_paragraphs(readme: str) -> list[str]:
    without_code = re.sub(r"```[\s\S]*?```", "", readme)
    paragraphs: list[str] = []
    buffer: list[str] = []
    for raw_line in without_code.splitlines():
        line = raw_line.strip()
        if not line:
            if buffer:
                paragraphs.append(strip_markdown(" ".join(buffer)))
                buffer.clear()
            continue
        if line.startswith(("#", "-", "*", "+", ">", "|", "```")):
            continue
        if line.startswith("[![") or line.startswith("![") or line.startswith("<"):
            continue
        buffer.append(line)
    if buffer:
        paragraphs.append(strip_markdown(" ".join(buffer)))
    return [p for p in paragraphs if len(p) >= 18]


def _extract_features(readme: str, info: RepoInfo) -> list[tuple[str, str]]:
    without_code = re.sub(r"```[\s\S]*?```", "", readme)
    features: list[tuple[str, str]] = []
    seen_titles: set[str] = set()

    # 1. Prefer bullet items with "Title: Detail" or "Title - Detail"
    for line in without_code.splitlines():
        stripped = line.strip()
        if not stripped.startswith(("- ", "* ", "+ ")):
            continue
        body = strip_markdown(stripped[2:].strip())
        if len(body) < 10:
            continue
        title, detail = _split_feature_line(body)
        key = title.lower()
        if key not in seen_titles:
            seen_titles.add(key)
            features.append((_truncate(title, 28), _truncate(detail, 76)))
        if len(features) >= 3:
            return features

    # 2. Fall back to non-boilerplate markdown headings
    for line in without_code.splitlines():
        match = re.match(r"^#{2,3}\s+(.+)$", line.strip())
        if not match:
            continue
        heading = strip_markdown(match.group(1))
        if not heading or heading.lower() in _IGNORED_HEADINGS:
            continue
        key = heading.lower()
        if key not in seen_titles:
            seen_titles.add(key)
            features.append((_truncate(heading, 28), f"Built-in {heading.lower()} workflow ready out of the box."))
        if len(features) >= 3:
            return features

    # 3. Deterministic fallbacks based on repo metadata
    fallbacks = [
        ("Zero-Friction Setup", f"Clean {info.language} workflow built for fast adoption."),
        ("Developer-First CLI", "Sensible defaults with full customization when needed."),
        ("Open Source Ready", f"Licensed under {info.license_name} and easy to extend."),
    ]
    for title, detail in fallbacks:
        if len(features) >= 3:
            break
        if title.lower() not in seen_titles:
            features.append((title, detail))
    return features[:3]


def _split_feature_line(body: str) -> tuple[str, str]:
    for sep in (": ", " - ", " — "):
        if sep in body:
            left, right = body.split(sep, 1)
            if 3 <= len(left) <= 36 and len(right) >= 8:
                return left.strip(), right.strip()
    words = body.split()
    title = " ".join(words[:3]) if len(words) >= 3 else body
    return title, body


_SHELL_LANGS = {
    "",
    "bash",
    "sh",
    "shell",
    "console",
    "zsh",
    "shell-session",
    "powershell",
    "ps1",
    "pwsh",
    "cmd",
    "bat",
    "text",
}

_OUTPUT_FIRST_TOKENS = {
    "INFO",
    "WARNING",
    "ERROR",
    "Successfully",
    "Collecting",
    "Requirement",
    "Downloading",
    "Installing",
}


def _is_good_sentence(paragraph: str) -> bool:
    stripped = paragraph.strip()
    if len(stripped) < 40 or len(stripped.split()) < 6:
        return False
    if stripped.endswith(":"):
        return False
    if "http" in stripped.lower():
        return False
    if re.match(r"^[A-Z][\w ]{0,24}:\s", stripped):
        return False
    return True


def _looks_like_command(line: str) -> bool:
    if not re.match(r"^[A-Za-z.][\w.+\-/]*(\s|$)", line):
        return False
    if line.endswith((":", "\\")):
        return False
    first_token = line.split()[0]
    if first_token in _OUTPUT_FIRST_TOKENS:
        return False
    return True


def _extract_commands(readme: str, info: RepoInfo) -> tuple[str, str]:
    code_blocks = re.findall(r"```([A-Za-z0-9_+-]*)[^\n]*\n([\s\S]*?)```", readme)
    install_cmd = ""
    git_clone_cmd = ""
    run_cmd = ""

    for lang, block in code_blocks:
        if lang.lower() not in _SHELL_LANGS:
            continue
        raw_lines = [raw_line.strip() for raw_line in block.splitlines()]
        has_prompt = any(ln.startswith("$ ") for ln in raw_lines)
        if has_prompt:
            candidates = [ln[2:].strip() for ln in raw_lines if ln.startswith("$ ")]
        else:
            candidates = [ln for ln in raw_lines if ln and not ln.startswith("#")]

        for line in candidates:
            if not line or line.startswith("#"):
                continue
            lower = line.lower()
            if lower.startswith("git clone"):
                if not git_clone_cmd:
                    git_clone_cmd = _truncate(line, 58)
                continue
            if any(lower.startswith(p) for p in _INSTALL_PREFIXES):
                if not install_cmd:
                    install_cmd = _truncate(line, 58)
                continue
            if lower.startswith(("cd ", "export ", "set ", "$env:", "source ", "python -m venv")):
                continue
            if not run_cmd and len(line) <= 64 and _looks_like_command(line):
                run_cmd = line
        if install_cmd and run_cmd:
            break

    if not install_cmd:
        if git_clone_cmd:
            install_cmd = git_clone_cmd
        elif info.language.lower() == "python":
            install_cmd = f"pip install {info.name}"
        elif info.language.lower() in {"javascript", "typescript"}:
            install_cmd = f"npm install {info.name}"
        else:
            install_cmd = f"git clone {info.html_url}"

    if not run_cmd:
        run_cmd = f"{info.name} --help"

    return install_cmd, run_cmd


def build_heuristic_script(info: RepoInfo) -> PromoScript:
    """Create a structured PromoScript purely from repo metadata and README."""
    paragraphs = _extract_paragraphs(info.readme_text)
    good_paragraphs = [p for p in paragraphs if _is_good_sentence(p)]
    raw_tagline = info.description or (
        good_paragraphs[0]
        if good_paragraphs
        else (paragraphs[0] if paragraphs else f"Open-source {info.language} project by {info.owner}.")
    )
    tagline_clean = strip_markdown(raw_tagline)
    tagline = _truncate(tagline_clean, 92)

    tagline_lower = tagline_clean.lower()
    hook_source = ""
    for candidate in good_paragraphs:
        cand_lower = candidate.strip().lower()
        if cand_lower == tagline_lower:
            continue
        if cand_lower.startswith(tagline_lower) or tagline_lower.startswith(cand_lower):
            continue
        hook_source = candidate
        break

    if not hook_source:
        if info.topics:
            top_topics = ", ".join(info.topics[:3])
            hook_source = f"Built for {top_topics} — ship faster without boilerplate."
        else:
            hook_source = f"Turn {info.name} into your fastest {info.language} workflow in seconds."
    hook = _truncate(hook_source, 96)

    features = _extract_features(info.readme_text, info)
    install_cmd, run_cmd = _extract_commands(info.readme_text, info)

    first = run_cmd.split()[0] if run_cmd else info.name
    terminal_output = [
        f"✓ Installed {info.name}",
        f"✓ {first} started",
        "✓ Ready",
    ]

    stats: dict[str, str] = {}
    if info.stars > 0:
        stats["stars"] = f"★ {_format_count(info.stars)}"
    if info.forks > 0:
        stats["forks"] = f"⑂ {_format_count(info.forks)}"
    if info.language:
        stats["language"] = info.language
    if info.license_name:
        stats["license"] = info.license_name

    return PromoScript(
        repo_name=info.name,
        full_name=info.full_name,
        tagline=tagline,
        hook=hook,
        features=features,
        install_cmd=install_cmd,
        run_cmd=run_cmd,
        terminal_output=terminal_output,
        cta_text="★ Star on GitHub",
        repo_url=info.html_url.replace("https://", ""),
        stats=stats,
    )


def enhance_with_gemini(info: RepoInfo, base: PromoScript, api_key: str) -> PromoScript:
    """Refine PromoScript copy using Gemini 4 Hydrogen, falling back safely on error."""
    if not api_key.strip():
        return base

    try:
        from google import genai
    except ImportError:
        return base

    readme_excerpt = info.readme_text[:4500]
    prompt = (
        "Create punchy promo-video copy for this GitHub repository. "
        "Return ONLY valid JSON with keys: "
        '"tagline" (max 85 chars), '
        '"hook" (max 90 chars, bold problem/value statement), '
        '"features" (array of exactly 3 objects with "title" max 26 chars and "detail" max 72 chars), '
        '"install_cmd" (single shell command max 55 chars), '
        '"run_cmd" (single shell command max 55 chars), '
        '"terminal_output" (array of 3 short status lines starting with "✓ ", max 48 chars each).\n\n'
        f"Repository: {info.full_name}\n"
        f"Language: {info.language}\n"
        f"Description: {info.description}\n"
        f"Topics: {', '.join(info.topics[:6])}\n\n"
        f"README excerpt:\n{readme_excerpt}"
    )

    try:
        client = genai.Client(api_key=api_key)
        interaction = client.interactions.create(
            model="gemini-4-hydrogen",
            input=prompt,
            system_instruction=(
                "You are a concise developer-marketing copywriter. "
                "Output strict JSON only with no markdown formatting."
            ),
        )
        raw_text = (interaction.output_text or "").strip()
        data = _parse_json_payload(raw_text)
        if not isinstance(data, dict):
            return base

        tagline = _clean_str(data.get("tagline"), base.tagline, 92)
        hook = _clean_str(data.get("hook"), base.hook, 96)
        install_cmd = _clean_str(data.get("install_cmd"), base.install_cmd, 58)
        run_cmd = _clean_str(data.get("run_cmd"), base.run_cmd, 64)

        features = _parse_features(data.get("features"), base.features)
        terminal_output = _parse_terminal_output(data.get("terminal_output"), base.terminal_output)

        return PromoScript(
            repo_name=base.repo_name,
            full_name=base.full_name,
            tagline=tagline,
            hook=hook,
            features=features,
            install_cmd=install_cmd,
            run_cmd=run_cmd,
            terminal_output=terminal_output,
            cta_text=base.cta_text,
            repo_url=base.repo_url,
            stats=base.stats,
        )
    except Exception:
        return base


def _parse_json_payload(text: str) -> object:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _clean_str(value: object, fallback: str, max_len: int) -> str:
    if isinstance(value, str) and value.strip():
        return _truncate(value.strip(), max_len)
    return fallback


def _parse_features(value: object, fallback: list[tuple[str, str]]) -> list[tuple[str, str]]:
    if not isinstance(value, list) or len(value) < 3:
        return fallback
    parsed: list[tuple[str, str]] = []
    for item in value[:3]:
        if isinstance(item, dict):
            title = str(item.get("title", "")).strip()
            detail = str(item.get("detail", "")).strip()
            if title and detail:
                parsed.append((_truncate(title, 28), _truncate(detail, 76)))
    return parsed if len(parsed) == 3 else fallback


def _parse_terminal_output(value: object, fallback: list[str]) -> list[str]:
    if not isinstance(value, list) or not value:
        return fallback
    lines = [_truncate(str(x).strip(), 52) for x in value[:3] if str(x).strip()]
    return lines if lines else fallback
