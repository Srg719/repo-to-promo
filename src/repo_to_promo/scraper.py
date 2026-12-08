"""Repository metadata and README scraping for GitHub URLs and local projects."""

from __future__ import annotations

import html
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import httpx

from . import __version__
from .models import RepoInfo

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 fallback
    tomllib = None  # type: ignore[assignment]


_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class RepoFetchError(RuntimeError):
    """Raised when repository metadata cannot be fetched or parsed."""


def parse_github_url(target: str) -> tuple[str, str] | None:
    """Parse a GitHub URL or owner/repo shorthand into (owner, repo).

    Returns None when the target does not represent a GitHub repository.
    """
    raw = target.strip()
    if not raw:
        return None

    # Reject obvious local paths (Windows drive letters, backslashes, relative dots).
    if "\\" in raw or raw.startswith((".", "/", "~")):
        return None
    if len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha():
        return None

    # Handle SSH remote form: git@github.com:owner/repo.git
    if raw.startswith("git@github.com:"):
        path_part = raw.split(":", 1)[1].strip("/")
        return _split_owner_repo(path_part)

    if "://" in raw or raw.lower().startswith("github.com/"):
        normalized = raw if "://" in raw else f"https://{raw}"
        parsed = urlparse(normalized)
        if parsed.netloc.lower() not in {"github.com", "www.github.com"}:
            return None
        return _split_owner_repo(parsed.path.strip("/"))

    if "/" in raw and " " not in raw:
        return _split_owner_repo(raw)

    return None


def _split_owner_repo(path_part: str) -> tuple[str, str] | None:
    parts = [p for p in path_part.split("/") if p]
    if len(parts) < 2:
        return None
    owner, repo = parts[0], parts[1]
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not owner or not repo:
        return None
    if not _OWNER_RE.match(owner) or not _REPO_RE.match(repo):
        return None
    return owner, repo


def fetch_github_repo(owner: str, repo: str, token: str | None = None) -> RepoInfo:
    """Fetch repository metadata and raw README from the GitHub REST API."""
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": f"repo-to-promo/{__version__}",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    api_base = f"https://api.github.com/repos/{owner}/{repo}"
    try:
        with httpx.Client(timeout=15.0, headers=headers, follow_redirects=True) as client:
            meta_resp = client.get(api_base)
            if meta_resp.status_code == 404:
                raise RepoFetchError(f"Repository '{owner}/{repo}' was not found on GitHub (404).")
            if meta_resp.status_code in (403, 429):
                return _fetch_github_fallback(client, owner, repo)
            meta_resp.raise_for_status()
            data = meta_resp.json()

            readme_text = ""
            readme_resp = client.get(
                f"{api_base}/readme",
                headers={**headers, "Accept": "application/vnd.github.raw+json"},
            )
            if readme_resp.status_code == 200:
                readme_text = readme_resp.text
    except httpx.HTTPError as exc:
        raise RepoFetchError(f"Network error fetching '{owner}/{repo}': {exc}") from exc

    license_obj = data.get("license") or {}
    license_name = license_obj.get("spdx_id") or license_obj.get("name") or "Open Source"
    if license_name == "NOASSERTION":
        license_name = "Custom"

    return RepoInfo(
        owner=data.get("owner", {}).get("login", owner),
        name=data.get("name", repo),
        full_name=data.get("full_name", f"{owner}/{repo}"),
        description=(data.get("description") or "").strip(),
        stars=int(data.get("stargazers_count", 0)),
        forks=int(data.get("forks_count", 0)),
        language=data.get("language") or "Code",
        license_name=license_name,
        topics=list(data.get("topics") or []),
        homepage=(data.get("homepage") or "").strip(),
        html_url=data.get("html_url", f"https://github.com/{owner}/{repo}"),
        readme_text=readme_text,
    )


def _parse_github_html_meta(html_text: str, owner: str, repo: str) -> tuple[str, str]:
    """Extract description and primary language from a public GitHub repo page."""
    desc = ""
    patterns = (
        r'<meta\b[^>]*\bname=["\']description["\'][^>]*\bcontent=["\']([^"\']*)["\']',
        r'<meta\b[^>]*\bcontent=["\']([^"\']*)["\'][^>]*\bname=["\']description["\']',
    )
    for pat in patterns:
        match = re.search(pat, html_text, re.IGNORECASE)
        if match:
            desc = html.unescape(match.group(1)).strip()
            break

    suffix = f" - {owner}/{repo}"
    if desc.endswith(suffix):
        desc = desc[: -len(suffix)].strip()
    contrib_marker = f"Contribute to {owner}/{repo} development by creating an account on GitHub."
    if desc == contrib_marker or desc.endswith(contrib_marker):
        desc = desc[: -len(contrib_marker)].strip()

    language = "Code"
    lang_match = re.search(
        r'itemprop=["\']programmingLanguage["\'][^>]*>([^<]+)<',
        html_text,
        re.IGNORECASE,
    )
    if lang_match:
        candidate = html.unescape(lang_match.group(1)).strip()
        if candidate:
            language = candidate

    return desc, language


def _parse_github_page_stats(html_text: str) -> dict[str, object]:
    """Parse stars, forks, license, topics, and homepage from embedded GitHub page JSON."""
    stars: int | None = None
    forks: int | None = None
    license_name: str | None = None
    topics: list[str] = []
    homepage = ""

    stars_match = re.search(r'"stargazerCount":(\d+)', html_text)
    if stars_match:
        stars = int(stars_match.group(1))

    forks_match = re.search(r'"forksCount":(\d+)', html_text)
    if forks_match:
        forks = int(forks_match.group(1))

    lic_match = re.search(r'"license":\{"spdxId":"([^"]*)"', html_text)
    if lic_match:
        spdx = html.unescape(lic_match.group(1)).strip()
        if spdx == "NOASSERTION":
            license_name = "Custom"
        elif spdx:
            license_name = spdx

    topics_match = re.search(r'"topics":\[(.*?)\]', html_text)
    if topics_match:
        topics = [html.unescape(t) for t in re.findall(r'"name":"([^"]+)"', topics_match.group(1))]

    site_match = re.search(r'"website":"([^"]*)"', html_text)
    if site_match:
        homepage = html.unescape(site_match.group(1)).strip()

    return {
        "stars": stars,
        "forks": forks,
        "license": license_name,
        "topics": topics,
        "homepage": homepage,
    }


_FENCE_LANG_MAP = {
    "python": "Python",
    "py": "Python",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "rust": "Rust",
    "go": "Go",
    "java": "Java",
    "ruby": "Ruby",
    "rb": "Ruby",
}

_SHELL_FENCE_LANGS = {"", "bash", "sh", "shell", "console", "zsh", "shell-session", "powershell", "ps1", "pwsh", "cmd", "bat", "text"}


def _infer_language_from_readme(readme: str) -> str:
    """Infer primary language from README install commands or fenced code blocks."""
    code_blocks = re.findall(r"```([A-Za-z0-9_+-]*)[^\n]*\n([\s\S]*?)```", readme)
    lang_counts: Counter[str] = Counter()

    for lang, block in code_blocks:
        lower_lang = lang.lower()
        if lower_lang in _FENCE_LANG_MAP:
            lang_counts[_FENCE_LANG_MAP[lower_lang]] += 1
        if lower_lang in _SHELL_FENCE_LANGS:
            for raw_line in block.splitlines():
                line = raw_line.strip().lstrip("$ ").strip().lower()
                if not line or line.startswith("#"):
                    continue
                if line.startswith(("pip ", "pip3 ", "pipx ", "uv ", "python ", "python3 ")):
                    return "Python"
                if line.startswith(("npm ", "pnpm ", "yarn ", "bun ", "npx ")):
                    return "JavaScript"
                if line.startswith("cargo "):
                    return "Rust"
                if line.startswith(("go install", "go get")):
                    return "Go"

    if lang_counts:
        return lang_counts.most_common(1)[0][0]
    return "Code"


def _fetch_github_fallback(client: httpx.Client, owner: str, repo: str) -> RepoInfo:
    """Fallback when api.github.com is rate-limited using public web + raw README."""
    ua = f"repo-to-promo/{__version__}"
    web_headers = {"User-Agent": ua, "Accept": "text/html"}
    page_url = f"https://github.com/{owner}/{repo}"
    page_resp = client.get(page_url, headers=web_headers)
    if page_resp.status_code == 404:
        raise RepoFetchError(f"Repository '{owner}/{repo}' was not found on GitHub (404).")
    if page_resp.status_code >= 400:
        raise RepoFetchError(
            "GitHub API rate limit reached and public fallback failed. "
            "Set GITHUB_TOKEN or pass a local repo path."
        )

    description, language = _parse_github_html_meta(page_resp.text, owner, repo)
    page_stats = _parse_github_page_stats(page_resp.text)

    readme_text = ""
    for readme_name in ("README.md", "readme.md", "README.rst", "README.txt"):
        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/HEAD/{readme_name}"
        raw_resp = client.get(raw_url, headers={"User-Agent": ua})
        if raw_resp.status_code == 200:
            readme_text = raw_resp.text
            break

    if language == "Code":
        language = _infer_language_from_readme(readme_text)

    stars = page_stats["stars"]
    forks = page_stats["forks"]
    license_name = page_stats["license"] or "Open Source"
    topics = page_stats["topics"]
    homepage = page_stats["homepage"]

    return RepoInfo(
        owner=owner,
        name=repo,
        full_name=f"{owner}/{repo}",
        description=description,
        stars=stars if isinstance(stars, int) else 0,
        forks=forks if isinstance(forks, int) else 0,
        language=language,
        license_name=str(license_name),
        topics=list(topics) if isinstance(topics, list) else [],
        homepage=str(homepage),
        html_url=page_url,
        readme_text=readme_text,
    )


def load_local_repo(path: Path) -> RepoInfo:
    """Load repository metadata and README from a local directory."""
    root = path.resolve()
    if not root.exists() or not root.is_dir():
        raise RepoFetchError(f"Local path does not exist or is not a directory: {root}")

    readme_text = _read_local_readme(root)
    name = root.name
    description = ""
    language = _detect_local_language(root)
    license_name = "MIT" if (root / "LICENSE").exists() or (root / "LICENSE.md").exists() else "Open Source"

    pyproject_meta = _read_pyproject_meta(root)
    if pyproject_meta:
        name = pyproject_meta.get("name") or name
        description = pyproject_meta.get("description") or description
        language = "Python"

    pkg_meta = _read_package_json_meta(root)
    if pkg_meta:
        name = pkg_meta.get("name") or name
        description = description or pkg_meta.get("description") or ""
        if language == "Code":
            language = "JavaScript"

    owner = "local"
    html_url = f"https://github.com/{owner}/{name}"
    remote_url = _get_git_remote_origin(root)
    if remote_url:
        parsed = parse_github_url(remote_url)
        if parsed:
            owner, remote_repo = parsed
            html_url = f"https://github.com/{owner}/{remote_repo}"

    return RepoInfo(
        owner=owner,
        name=name,
        full_name=f"{owner}/{name}",
        description=description,
        stars=0,
        forks=0,
        language=language,
        license_name=license_name,
        topics=[],
        homepage="",
        html_url=html_url,
        readme_text=readme_text,
    )


def _parse_github_html_meta(html_text: str, owner: str, repo: str) -> tuple[str, str]:
    """Extract description and primary language from a public GitHub repo page."""
    desc = ""
    patterns = (
        r'<meta\b[^>]*\bname=["\']description["\'][^>]*\bcontent=["\']([^"\']*)["\']',
        r'<meta\b[^>]*\bcontent=["\']([^"\']*)["\'][^>]*\bname=["\']description["\']',
    )
    for pat in patterns:
        match = re.search(pat, html_text, re.IGNORECASE)
        if match:
            desc = html.unescape(match.group(1)).strip()
            break

    suffix = f" - {owner}/{repo}"
    if desc.endswith(suffix):
        desc = desc[: -len(suffix)].strip()
    contrib_marker = f"Contribute to {owner}/{repo} development by creating an account on GitHub."
    if desc == contrib_marker or desc.endswith(contrib_marker):
        desc = desc[: -len(contrib_marker)].strip()

    language = "Code"
    lang_match = re.search(
        r'itemprop=["\']programmingLanguage["\'][^>]*>([^<]+)<',
        html_text,
        re.IGNORECASE,
    )
    if lang_match:
        candidate = html.unescape(lang_match.group(1)).strip()
        if candidate:
            language = candidate

    return desc, language


def _parse_github_page_stats(html_text: str) -> dict[str, object]:
    """Parse stars, forks, license, topics, and homepage from embedded GitHub page JSON."""
    stars: int | None = None
    forks: int | None = None
    license_name: str | None = None
    topics: list[str] = []
    homepage = ""

    stars_match = re.search(r'"stargazerCount":(\d+)', html_text)
    if stars_match:
        stars = int(stars_match.group(1))

    forks_match = re.search(r'"forksCount":(\d+)', html_text)
    if forks_match:
        forks = int(forks_match.group(1))

    lic_match = re.search(r'"license":\{"spdxId":"([^"]*)"', html_text)
    if lic_match:
        spdx = html.unescape(lic_match.group(1)).strip()
        if spdx == "NOASSERTION":
            license_name = "Custom"
        elif spdx:
            license_name = spdx

    topics_match = re.search(r'"topics":\[(.*?)\]', html_text)
    if topics_match:
        topics = [html.unescape(t) for t in re.findall(r'"name":"([^"]+)"', topics_match.group(1))]

    site_match = re.search(r'"website":"([^"]*)"', html_text)
    if site_match:
        homepage = html.unescape(site_match.group(1)).strip()

    return {
        "stars": stars,
        "forks": forks,
        "license": license_name,
        "topics": topics,
        "homepage": homepage,
    }


_FENCE_LANG_MAP = {
    "python": "Python",
    "py": "Python",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "rust": "Rust",
    "go": "Go",
    "java": "Java",
    "ruby": "Ruby",
    "rb": "Ruby",
}

_SHELL_FENCE_LANGS = {"", "bash", "sh", "shell", "console", "zsh", "shell-session", "powershell", "ps1", "pwsh", "cmd", "bat", "text"}


def _infer_language_from_readme(readme: str) -> str:
    """Infer primary language from README install commands or fenced code blocks."""
    code_blocks = re.findall(r"```([A-Za-z0-9_+-]*)[^\n]*\n([\s\S]*?)```", readme)
    lang_counts: Counter[str] = Counter()

    for lang, block in code_blocks:
        lower_lang = lang.lower()
        if lower_lang in _FENCE_LANG_MAP:
            lang_counts[_FENCE_LANG_MAP[lower_lang]] += 1
        if lower_lang in _SHELL_FENCE_LANGS:
            for raw_line in block.splitlines():
                line = raw_line.strip().lstrip("$ ").strip().lower()
                if not line or line.startswith("#"):
                    continue
                if line.startswith(("pip ", "pip3 ", "pipx ", "uv ", "python ", "python3 ")):
                    return "Python"
                if line.startswith(("npm ", "pnpm ", "yarn ", "bun ", "npx ")):
                    return "JavaScript"
                if line.startswith("cargo "):
                    return "Rust"
                if line.startswith(("go install", "go get")):
                    return "Go"

    if lang_counts:
        return lang_counts.most_common(1)[0][0]
    return "Code"


def _fetch_github_fallback(client: httpx.Client, owner: str, repo: str) -> RepoInfo:
    """Fallback when api.github.com is rate-limited using public web + raw README."""
    ua = f"repo-to-promo/{__version__}"
    web_headers = {"User-Agent": ua, "Accept": "text/html"}
    page_url = f"https://github.com/{owner}/{repo}"
    page_resp = client.get(page_url, headers=web_headers)
    if page_resp.status_code == 404:
        raise RepoFetchError(f"Repository '{owner}/{repo}' was not found on GitHub (404).")
    if page_resp.status_code >= 400:
        raise RepoFetchError(
            "GitHub API rate limit reached and public fallback failed. "
            "Set GITHUB_TOKEN or pass a local repo path."
        )

    description, language = _parse_github_html_meta(page_resp.text, owner, repo)
    page_stats = _parse_github_page_stats(page_resp.text)

    readme_text = ""
    for readme_name in ("README.md", "readme.md", "README.rst", "README.txt"):
        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/HEAD/{readme_name}"
        raw_resp = client.get(raw_url, headers={"User-Agent": ua})
        if raw_resp.status_code == 200:
            readme_text = raw_resp.text
            break

    if language == "Code":
        language = _infer_language_from_readme(readme_text)

    stars = page_stats["stars"]
    forks = page_stats["forks"]
    license_name = page_stats["license"] or "Open Source"
    topics = page_stats["topics"]
    homepage = page_stats["homepage"]

    return RepoInfo(
        owner=owner,
        name=repo,
        full_name=f"{owner}/{repo}",
        description=description,
        stars=stars if isinstance(stars, int) else 0,
        forks=forks if isinstance(forks, int) else 0,
        language=language,
        license_name=str(license_name),
        topics=list(topics) if isinstance(topics, list) else [],
        homepage=str(homepage),
        html_url=page_url,
        readme_text=readme_text,
    )


def _read_local_readme(root: Path) -> str:
    candidates = ["README.md", "readme.md", "README.MD", "README.rst", "README.txt", "README"]
    for filename in candidates:
        candidate = root / filename
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8", errors="ignore")
    return ""


def _read_pyproject_meta(root: Path) -> dict[str, str]:
    pyproject_path = root / "pyproject.toml"
    if not pyproject_path.is_file():
        return {}
    text = pyproject_path.read_text(encoding="utf-8", errors="ignore")
    if tomllib is not None:
        try:
            parsed = tomllib.loads(text)
            project = parsed.get("project", {})
            return {
                "name": str(project.get("name", "")).strip(),
                "description": str(project.get("description", "")).strip(),
            }
        except Exception:
            return {}
    name_match = re.search(r'^name\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
    desc_match = re.search(r'^description\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
    return {
        "name": name_match.group(1).strip() if name_match else "",
        "description": desc_match.group(1).strip() if desc_match else "",
    }


def _read_package_json_meta(root: Path) -> dict[str, str]:
    pkg_path = root / "package.json"
    if not pkg_path.is_file():
        return {}
    try:
        data = json.loads(pkg_path.read_text(encoding="utf-8", errors="ignore"))
        return {
            "name": str(data.get("name", "")).strip(),
            "description": str(data.get("description", "")).strip(),
        }
    except Exception:
        return {}


def _detect_local_language(root: Path) -> str:
    if (root / "pyproject.toml").exists() or (root / "requirements.txt").exists():
        return "Python"
    if (root / "tsconfig.json").exists():
        return "TypeScript"
    if (root / "package.json").exists():
        return "JavaScript"
    if (root / "Cargo.toml").exists():
        return "Rust"
    if (root / "go.mod").exists():
        return "Go"
    return "Code"


def _get_git_remote_origin(root: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "config", "--get", "remote.origin.url"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            val = proc.stdout.strip()
            return val or None
    except Exception:
        return None
    return None
