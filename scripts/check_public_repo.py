"""Check tracked repository text for material that must not be published."""

from __future__ import annotations

import argparse
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from re import Pattern

_BINARY_SUFFIXES = {
    ".avif",
    ".duckdb",
    ".gif",
    ".ico",
    ".jpeg",
    ".jpg",
    ".joblib",
    ".pdf",
    ".png",
    ".pyc",
    ".webp",
    ".woff",
    ".woff2",
    ".zip",
}
_IGNORED_PATHS = {"tests/test_public_repo.py", "uv.lock"}
_REDACTED = "[redacted]"

# Character classes keep the scanner source from matching its own rule definitions.
RULES: dict[str, tuple[Pattern[str], ...]] = {
    "conversation-artifact": (
        re.compile(r"(?i)\bsystem[ \t]+prompt\b"),
        re.compile(r"(?i)\bexported[ \t]+conversation\b"),
        re.compile(r"(?i)\bchat[g]pt\b"),
        re.compile(r"(?i)\bclau[d]e\b"),
    ),
    "local-path": (
        re.compile(r"/Users/[A-Za-z0-9._-]+/"),
        re.compile(r"/home/[A-Za-z0-9._-]+/"),
    ),
    "secret": (re.compile(r"""(?i)(api[_-]?k[e]y|se[c]ret|to[k]en)\s*=\s*['"][^'"]+"""),),
    "working-document": (re.compile(r"^docs/superpowers/"),),
}


@dataclass(frozen=True, order=True)
class Finding:
    """One redacted repository hygiene finding."""

    path: str
    line: int
    rule: str
    excerpt: str = _REDACTED


def _git_tracked_paths(root: Path) -> list[str] | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached"],
            check=True,
            capture_output=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return [
        item.decode("utf-8", errors="surrogateescape")
        for item in result.stdout.split(b"\0")
        if item
    ]


def _candidate_paths(root: Path) -> list[tuple[str, Path]]:
    tracked = _git_tracked_paths(root)
    if tracked is not None:
        return [(relative, root / relative) for relative in tracked]

    return [
        (path.relative_to(root).as_posix(), path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and ".git" not in path.relative_to(root).parts
    ]


def _is_ignored(relative: str, path: Path) -> bool:
    return (
        relative in _IGNORED_PATHS
        or path.suffix.lower() in _BINARY_SUFFIXES
        or path.name.endswith(".lock")
    )


def _read_text(path: Path) -> str | None:
    try:
        content = path.read_bytes()
    except OSError:
        return None
    if b"\0" in content:
        return None
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return None


def scan_repository(root: Path) -> list[Finding]:
    """Return redacted findings from tracked UTF-8 text under ``root``."""
    root = root.resolve()
    findings: list[Finding] = []

    for relative, path in _candidate_paths(root):
        if _is_ignored(relative, path):
            continue
        if any(pattern.search(relative) for pattern in RULES["working-document"]):
            findings.append(Finding(relative, 1, "working-document"))
            continue

        content = _read_text(path)
        if content is None:
            continue
        for line_number, line in enumerate(content.splitlines(), start=1):
            for rule, patterns in RULES.items():
                if rule == "working-document":
                    continue
                if any(pattern.search(line) for pattern in patterns):
                    findings.append(Finding(relative, line_number, rule))

    return sorted(findings)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the public repository check and return a shell-compatible exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root (defaults to the project root)",
    )
    args = parser.parse_args(argv)
    findings = scan_repository(args.root)

    if not findings:
        print("Public repository check passed.")
        return 0

    print(f"Public repository check failed with {len(findings)} finding(s):")
    for finding in findings:
        print(f"{finding.path}:{finding.line}: {finding.rule}: {finding.excerpt}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
