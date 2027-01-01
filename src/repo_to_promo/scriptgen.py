"""Generate structured 6-scene promo scripts and spoken narration heuristically or via Gemini AI."""

from __future__ import annotations

import json
import re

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

_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U00002600-\U000026FF"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)

_HYPE_RE = re.compile(
    r"\b(supercharge|seamless(?:ly)?|unlock|magic(?:ally)?|revolutioniz(?:e|ing)|game[- ]chang(?:er|ing)|blazing(?:ly)?)\b",
    flags=re.IGNORECASE,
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


def sanitize_copy(text: str, strip_trailing_period: bool = False) -> str:
    """Remove emojis, missing-glyph symbols, exclamation marks, and stray markdown noise."""
    cleaned = _EMOJI_RE.sub("", strip_markdown(text))
    for src, dst in (("→", "->"), ("⇒", "=>"), ("←", "<-"), ("↔", "<->"), ("✓", ""), ("★", ""), ("⑂", "")):
        cleaned = cleaned.replace(src, dst)
    cleaned = cleaned.replace("!", "")
    cleaned = _HYPE_RE.sub("", cleaned)
    # Fix stray space before file extensions caused by inline code stripping (e.g. "README .gif").
    cleaned = re.sub(r"\s+\.(gif|mp4|md|py|js|ts|json|toml|yml|yaml|txt)\b", r".\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if strip_trailing_period:
        cleaned = cleaned.rstrip(". ")
    return cleaned


def _truncate(text: str, max_len: int) -> str:
    text = text.strip()
    if len(text) <= max_len:
        return text
    cut = text[: max_len - 3].rsplit(" ", 1)[0].strip()
    if len(cut) >= int(max_len * 0.5):
        return f"{cut}..."
    return f"{text[: max_len - 3].rstrip()}..."


def _clean_headline(text: str, max_words: int = 8, max_chars: int = 58) -> str:
    """Craft a crisp headline that ends cleanly without mid-word ellipsis."""
    cleaned = sanitize_copy(text, strip_trailing_period=True)
    # Prefer clause before a long dash or parenthetical.
    for sep in (" — ", " - ", "; ", " ("):
        if sep in cleaned:
            head = cleaned.split(sep, 1)[0].strip()
            if len(head.split()) >= 4:
                cleaned = head
                break
    words = cleaned.split()
    if len(words) > max_words:
        cleaned = " ".join(words[:max_words])
    if len(cleaned) > max_chars:
        kept: list[str] = []
        for word in cleaned.split():
            candidate = " ".join(kept + [word])
            if len(candidate) > max_chars and kept:
                break
            kept.append(word)
        cleaned = " ".join(kept)
    cleaned = cleaned.rstrip(",;:-–—. ")
    return cleaned or "Developer tool"


def _clean_sentence(text: str, max_chars: int = 108) -> str:
    """Trim to a complete clause or word boundary without dangling prepositions."""
    cleaned = sanitize_copy(text, strip_trailing_period=True)
    if len(cleaned) <= max_chars:
        return cleaned
    head = cleaned[:max_chars]
    for sep in (". ", "; ", " — "):
        pos = head.rfind(sep)
        if pos >= int(max_chars * 0.45):
            return head[:pos].rstrip(",;:-–—. ")
    cut = head.rsplit(" ", 1)[0].rstrip(",;:-–—. ")
    # Avoid ending awkwardly on trailing prepositions/articles/conjunctions.
    dangling = {"a", "an", "the", "and", "or", "for", "to", "of", "in", "on", "with", "at", "by", "ready"}
    words = cut.split()
    while len(words) > 4 and words[-1].lower().strip(",;:") in dangling:
        words.pop()
    return " ".join(words).rstrip(",;:-–—. ")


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
        title = sanitize_copy(title, strip_trailing_period=True)
        detail = sanitize_copy(detail, strip_trailing_period=True)
        key = title.lower()
        if key and key not in seen_titles:
            seen_titles.add(key)
            features.append((_truncate(title, 30), _clean_sentence(detail, 82)))
        if len(features) >= 3:
            return features

    # 2. Fall back to non-boilerplate markdown headings
    for line in without_code.splitlines():
        match = re.match(r"^#{2,3}\s+(.+)$", line.strip())
        if not match:
            continue
        heading = sanitize_copy(match.group(1), strip_trailing_period=True)
        if not heading or heading.lower() in _IGNORED_HEADINGS:
            continue
        key = heading.lower()
        if key not in seen_titles:
            seen_titles.add(key)
            features.append((_truncate(heading, 30), f"Built-in {heading.lower()} workflow ready out of the box"))
        if len(features) >= 3:
            return features

    # 3. Deterministic fallbacks based on repo metadata
    fallbacks = [
        ("Zero-friction setup", f"Clean {info.language} workflow built for fast adoption"),
        ("Developer-first CLI", "Sensible defaults with full control when needed"),
        ("Open source ready", f"Licensed under {info.license_name} and simple to extend"),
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
                    git_clone_cmd = _truncate(line, 68)
                continue
            if any(lower.startswith(p) for p in _INSTALL_PREFIXES):
                if not install_cmd:
                    install_cmd = _truncate(line, 68)
                continue
            if lower.startswith(("cd ", "export ", "set ", "$env:", "source ", "python -m venv")):
                continue
            if not run_cmd and len(line) <= 72 and _looks_like_command(line):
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


def _build_meta_chips(info: RepoInfo) -> list[str]:
    chips: list[str] = []
    if info.runtime_hint:
        chips.append(info.runtime_hint)
    elif info.language:
        chips.append(info.language)
    if info.license_name:
        chips.append(info.license_name)
    if info.stars > 0:
        chips.append(f"{_format_count(info.stars)} stars")
    else:
        chips.append("Open source")
    return chips[:3]


def _build_pipeline_steps(info: RepoInfo, features: list[tuple[str, str]], run_cmd: str) -> list[tuple[str, str]]:
    """Build 4 concrete numbered workflow steps for the Pipeline scene."""
    steps: list[tuple[str, str]] = [
        ("Install once", f"Runs cleanly with {info.runtime_hint or info.language}"),
    ]
    for title, detail in features[:2]:
        steps.append((_clean_headline(title, max_words=4, max_chars=28), _clean_sentence(detail, 58)))
    run_short = run_cmd.split()[0] if run_cmd else info.name
    steps.append(("Ship immediately", f"Start with {run_short} and zero manual setup"))
    return steps[:4]


def _build_storyboard_items(
    info: RepoInfo,
    features: list[tuple[str, str]],
    run_cmd: str,
) -> list[tuple[str, str, str]]:
    """Build 4 miniature storyboard cards for the Capabilities filmstrip."""
    items: list[tuple[str, str, str]] = []
    for idx, (title, detail) in enumerate(features[:3]):
        items.append((f"0{idx + 1} {_clean_headline(title, max_words=3, max_chars=22)}", _clean_sentence(detail, 46), "core"))
    run_label = run_cmd if len(run_cmd) <= 28 else (run_cmd.split()[0] if run_cmd else info.name)
    items.append(("04 Quickstart", f"Launch via {run_label}", "cli"))
    return items[:4]


def _build_showcase_tabs(
    info: RepoInfo,
    features: list[tuple[str, str]],
    install_cmd: str,
    run_cmd: str,
    repo_url: str,
) -> list[tuple[str, str, list[str]]]:
    """Build 3 real content tabs for the Showcase segmented switcher."""
    quickstart_lines = [
        f"$ {install_cmd}",
        f"  Installed {info.name}",
        f"$ {run_cmd}",
        "  Ready",
    ]
    if info.code_snippet.strip():
        raw_lines = [ln for ln in info.code_snippet.splitlines() if ln.strip()][:6]
        tab2 = (info.code_lang or "Code", "Example snippet from README", raw_lines)
    else:
        feat_lines = [f"0{i + 1}  {title}: {detail}" for i, (title, detail) in enumerate(features[:3])]
        tab2 = ("Features", "Extracted highlights", feat_lines)

    stack_lines: list[str] = [
        f"Repository  {repo_url}",
        f"Language    {info.language}",
        f"License     {info.license_name}",
    ]
    if info.repo_files:
        stack_lines.append("Layout      " + "  ".join(info.repo_files[:4]))
    elif info.topics:
        stack_lines.append("Topics      " + ", ".join(info.topics[:4]))
    tab3 = ("Stack", "Project metadata and structure", stack_lines)
    return [
        ("Quickstart", "Install and run in seconds", quickstart_lines),
        tab2,
        tab3,
    ]


def _build_spec_cards(info: RepoInfo, features: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    """Build 3 grounded spec cards for the Architecture scene."""
    runtime_badge = info.runtime_hint or info.language
    top_langs = list(info.languages.keys())[:2]
    lang_summary = " and ".join(top_langs) if top_langs else info.language
    card1 = (
        f"Built in {info.language}",
        runtime_badge,
        f"Primary stack uses {lang_summary} with a compact, readable codebase.",
    )
    f0_title, f0_detail = features[0] if features else ("Core workflow", "Focused single-purpose design.")
    card2 = (
        _clean_headline(f0_title, max_words=4, max_chars=26),
        "ready",
        _clean_sentence(f0_detail, 76),
    )
    if info.stars > 0:
        badge3 = f"{_format_count(info.stars)} stars"
        desc3 = f"Licensed under {info.license_name}. {_format_count(info.forks)} forks on GitHub."
    else:
        badge3 = info.license_name
        desc3 = "Open source and ready to clone, inspect, and adapt for your workflow."
    card3 = ("Open source", badge3, desc3)
    return [card1, card2, card3]


def _spoken_repo_name(name: str) -> str:
    return name.replace("-", " ").replace("_", " ").strip() or name


def _build_narration(
    info: RepoInfo,
    headline: str,
    features: list[tuple[str, str]],
    repo_url: str,
) -> list[str]:
    """Generate 6 concise, conversational voiceover lines (one per scene)."""
    spoken = _spoken_repo_name(info.name)
    f_titles = [sanitize_copy(t, strip_trailing_period=True) for t, _ in features[:3]]
    feat_list = ", ".join(f_titles[:-1]) + f", and {f_titles[-1]}" if len(f_titles) == 3 else ", ".join(f_titles)
    runtime = info.runtime_hint or info.language
    lic = info.license_name or "open source"
    return [
        f"Meet {spoken}. {headline}. Built with {runtime} and ready in one command.",
        f"Here is how the workflow runs. Install {spoken}, execute one command, and inspect the live output immediately.",
        f"Key highlights include {feat_list}. Every piece is designed to stay fast and predictable.",
        f"Switch between quickstart commands, real code examples, and project structure right from the documentation.",
        f"Under the hood it is clean {info.language}, licensed under {lic}, with a layout that is easy to extend.",
        f"Try {spoken} today on GitHub at {repo_url}. Free and open source.",
    ]


def build_heuristic_script(info: RepoInfo) -> PromoScript:
    """Create a structured 6-scene PromoScript purely from repo metadata and README."""
    paragraphs = _extract_paragraphs(info.readme_text)
    good_paragraphs = [p for p in paragraphs if _is_good_sentence(p)]
    raw_tagline = info.description or (
        good_paragraphs[0]
        if good_paragraphs
        else (paragraphs[0] if paragraphs else f"Open-source {info.language} project by {info.owner}")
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

    headline = _clean_headline(raw_tagline)
    subtitle = _clean_sentence(hook_source if hook_source.lower() != tagline_lower else tagline_clean, 108)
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

    repo_url = info.html_url.replace("https://", "")
    meta_chips = _build_meta_chips(info)
    pipeline_steps = _build_pipeline_steps(info, features, run_cmd)
    storyboard_items = _build_storyboard_items(info, features, run_cmd)
    showcase_tabs = _build_showcase_tabs(info, features, install_cmd, run_cmd, repo_url)
    spec_cards = _build_spec_cards(info, features)
    code_lines = [ln for ln in info.code_snippet.splitlines() if ln.strip()][:8] if info.code_snippet else []
    narration = _build_narration(info, headline, features, repo_url)

    return PromoScript(
        repo_name=info.name,
        full_name=info.full_name,
        tagline=tagline,
        hook=hook,
        features=features,
        install_cmd=install_cmd,
        run_cmd=run_cmd,
        terminal_output=terminal_output,
        cta_text="Star on GitHub",
        repo_url=repo_url,
        stats=stats,
        version=info.version,
        headline=headline,
        subtitle=subtitle,
        meta_chips=meta_chips,
        pipeline_steps=pipeline_steps,
        storyboard_items=storyboard_items,
        showcase_tabs=showcase_tabs,
        spec_cards=spec_cards,
        code_snippet=code_lines,
        code_lang=info.code_lang,
        repo_files=list(info.repo_files),
        languages=dict(info.languages),
        narration=narration,
        icon_path=info.icon_path,
    )


def enhance_with_gemini(info: RepoInfo, base: PromoScript, api_key: str) -> PromoScript:
    """Refine PromoScript copy and narration using Gemini 4 Hydrogen, falling back safely on error."""
    if not api_key.strip():
        return base

    try:
        from google import genai
    except ImportError:
        return base

    readme_excerpt = info.readme_text[:4500]
    prompt = (
        "Create concise, calm, anti-hype promo-video copy for this GitHub repository. "
        "No emojis, no exclamation marks. Return ONLY valid JSON with keys: "
        '"headline" (4-8 words, max 54 chars, no period), '
        '"tagline" (max 85 chars), '
        '"hook" (max 90 chars, clear value statement), '
        '"features" (array of exactly 3 objects with "title" max 26 chars and "detail" max 72 chars), '
        '"install_cmd" (single shell command max 64 chars), '
        '"run_cmd" (single shell command max 64 chars), '
        '"terminal_output" (array of 3 short status lines starting with "✓ ", max 48 chars each), '
        '"pipeline_steps" (optional array of 4 objects with "title" and "detail"), '
        '"spec_cards" (optional array of 3 objects with "title", "badge", "description"), '
        '"narration" (optional array of 6 natural spoken sentences, 12-18 words each).\n\n'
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
                "You are a restrained developer-marketing copywriter. "
                "Never use hype adjectives, emojis, or exclamation marks. "
                "Output strict JSON only with no markdown formatting."
            ),
        )
        raw_text = (interaction.output_text or "").strip()
        data = _parse_json_payload(raw_text)
        if not isinstance(data, dict):
            return base

        tagline = _clean_str(data.get("tagline"), base.tagline, 92)
        hook = _clean_str(data.get("hook"), base.hook, 96)
        headline_raw = data.get("headline")
        headline = (
            _clean_headline(headline_raw)
            if isinstance(headline_raw, str) and headline_raw.strip()
            else base.headline
        )
        install_cmd = _clean_str(data.get("install_cmd"), base.install_cmd, 68)
        run_cmd = _clean_str(data.get("run_cmd"), base.run_cmd, 72)

        features = _parse_features(data.get("features"), base.features)
        terminal_output = _parse_terminal_output(data.get("terminal_output"), base.terminal_output)
        pipeline_steps = _parse_pipeline_steps(data.get("pipeline_steps"), base.pipeline_steps)
        spec_cards = _parse_spec_cards(data.get("spec_cards"), base.spec_cards)
        narration = _parse_narration(data.get("narration"), base.narration)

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
            version=base.version,
            headline=headline,
            subtitle=_clean_sentence(hook, 108),
            meta_chips=base.meta_chips,
            pipeline_steps=pipeline_steps,
            storyboard_items=_build_storyboard_items(info, features, run_cmd),
            showcase_tabs=_build_showcase_tabs(info, features, install_cmd, run_cmd, base.repo_url),
            spec_cards=spec_cards,
            code_snippet=base.code_snippet,
            code_lang=base.code_lang,
            repo_files=base.repo_files,
            languages=base.languages,
            narration=narration,
            icon_path=base.icon_path,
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
        return _truncate(sanitize_copy(value), max_len)
    return fallback


def _parse_features(value: object, fallback: list[tuple[str, str]]) -> list[tuple[str, str]]:
    if not isinstance(value, list) or len(value) < 3:
        return fallback
    parsed: list[tuple[str, str]] = []
    for item in value[:3]:
        if isinstance(item, dict):
            title = sanitize_copy(str(item.get("title", "")), strip_trailing_period=True)
            detail = sanitize_copy(str(item.get("detail", "")), strip_trailing_period=True)
            if title and detail:
                parsed.append((_truncate(title, 30), _clean_sentence(detail, 82)))
    return parsed if len(parsed) == 3 else fallback


def _parse_terminal_output(value: object, fallback: list[str]) -> list[str]:
    if not isinstance(value, list) or not value:
        return fallback
    lines = [_truncate(str(x).strip(), 52) for x in value[:3] if str(x).strip()]
    return lines if lines else fallback


def _parse_pipeline_steps(value: object, fallback: list[tuple[str, str]]) -> list[tuple[str, str]]:
    if not isinstance(value, list) or len(value) < 4:
        return fallback
    parsed: list[tuple[str, str]] = []
    for item in value[:4]:
        if isinstance(item, dict):
            title = sanitize_copy(str(item.get("title", "")), strip_trailing_period=True)
            detail = sanitize_copy(str(item.get("detail", "")), strip_trailing_period=True)
            if title and detail:
                parsed.append((_truncate(title, 28), _clean_sentence(detail, 60)))
    return parsed if len(parsed) == 4 else fallback


def _parse_spec_cards(value: object, fallback: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    if not isinstance(value, list) or len(value) < 3:
        return fallback
    parsed: list[tuple[str, str, str]] = []
    for item in value[:3]:
        if isinstance(item, dict):
            title = sanitize_copy(str(item.get("title", "")), strip_trailing_period=True)
            badge = sanitize_copy(str(item.get("badge", "")), strip_trailing_period=True)
            desc = sanitize_copy(str(item.get("description", "")))
            if title and desc:
                parsed.append((_truncate(title, 28), _truncate(badge, 20), _clean_sentence(desc, 84)))
    return parsed if len(parsed) == 3 else fallback


def _parse_narration(value: object, fallback: list[str]) -> list[str]:
    if not isinstance(value, list) or len(value) < 6:
        return fallback
    lines = [sanitize_copy(str(x)) for x in value[:6] if str(x).strip()]
    return lines if len(lines) == 6 else fallback
