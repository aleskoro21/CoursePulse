"""Check tracked repository text for material that must not be published."""

from __future__ import annotations

import argparse
import os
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
    "secret": (
        re.compile(
            r"""(?ix)
            \b(?:[a-z0-9]+[_-])*
            (?:api[_-]?k[e]y|client[_-]?se[c]ret|access[_-]?to[k]en|
               auth[_-]?to[k]en|private[_-]?k[e]y|password|se[c]ret|to[k]en)
            \s*=\s*
            (?P<quote>["'])
            (?!<?(?:redacted|placeholder|example|changeme|your[-_ a-z0-9]*)>?(?P=quote))
            [^'"\r\n]{8,}
            (?P=quote)
            """
        ),
        re.compile(
            r"""(?x)
            ^[ \t]*(?:export[ \t]+)?
            (?:[A-Z][A-Z0-9]*_)*
            (?:API_?K[E]Y|CLIENT_?SE[C]RET|ACCESS_?TO[K]EN|AUTH_?TO[K]EN|
               PRIVATE_?K[E]Y|PASSWORD|SE[C]RET|TO[K]EN)
            [ \t]*=[ \t]*
            (?!["'$<{\[])
            (?!redacted\b|placeholder\b|example\b|changeme\b|your[-_])
            [-A-Za-z0-9_./+=:@%]{12,}
            [ \t]*(?:\#.*)?$
            """
        ),
        re.compile(
            r"""(?ix)
            ["']?
            (?:api[_-]?k[e]y|client[_-]?se[c]ret|access[_-]?to[k]en|
               auth[_-]?to[k]en|private[_-]?k[e]y|password|se[c]ret|to[k]en)
            ["']?[ \t]*:[ \t]*
            (?:
                ["'](?!<?(?:redacted|placeholder|example|changeme|your[-_ a-z0-9]*)>?["'])
                [^'"\r\n]{8,}["']
                |
                (?!redacted\b|placeholder\b|example\b|changeme\b|your[-_])
                [-A-Za-z0-9_./+=:@%]{12,}
            )
            """
        ),
        re.compile(
            r"""(?ix)\bBearer[ \t]+
            (?!example\b|placeholder\b|redacted\b)
            [A-Za-z0-9._~+/-]{16,}={0,2}\b
            """
        ),
        re.compile(
            r"-{5}BEGIN[ \t]+(?:RSA[ \t]+|EC[ \t]+|OPENSSH[ \t]+)?"
            r"PRIVAT[E][ \t]+KEY-{5}"
        ),
        re.compile(
            r"""(?x)
            \b(?:
                gh[pousr]_[A-Za-z0-9]{20,}
                |github_pa[t]_[A-Za-z0-9_]{20,}
                |AKI[A][0-9A-Z]{16}
                |AIz[a][A-Za-z0-9_-]{35}
                |xox[baprs]-[A-Za-z0-9-]{10,}
                |sk_liv[e]_[A-Za-z0-9]{16,}
                |glpa[t]-[A-Za-z0-9_-]{20,}
            )\b
            """
        ),
    ),
    "working-document": (
        re.compile(r"^docs/superpowers/"),
        re.compile(r"^\.superpowers/"),
    ),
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
        if (path.is_symlink() or path.is_file()) and ".git" not in path.relative_to(root).parts
    ]


def _is_ignored(relative: str, path: Path) -> bool:
    if path.is_symlink():
        return False
    return (
        relative in _IGNORED_PATHS
        or path.suffix.lower() in _BINARY_SUFFIXES
        or path.name.endswith(".lock")
    )


def _read_text(path: Path) -> str | None:
    if path.is_symlink():
        try:
            return os.readlink(path)
        except OSError:
            return None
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
