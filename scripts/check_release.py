"""Validate a source distribution before publishing it."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

if __package__:
    from scripts.check_public_repo import scan_repository
else:
    from check_public_repo import scan_repository

_REQUIRED_MEMBERS = {
    "LICENSE",
    "README.md",
    "pyproject.toml",
    "scripts/check_public_repo.py",
    "scripts/check_release.py",
    "src/coursepulse/__init__.py",
    "data/demo/studentInfo.csv",
}
_FORBIDDEN_PARTS = {".git", ".superpowers", ".worktrees", "__pycache__"}
_FORBIDDEN_FILES = {".coverage", ".env", ".streamlit/secrets.toml"}


def _member_parts(name: str) -> tuple[str, ...]:
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or not path.parts
        or ".." in path.parts
        or "\\" in name
        or ":" in path.parts[0]
    ):
        raise ValueError(f"unsafe archive member: {name!r}")
    return path.parts


def _archive_layout(archive: Path) -> tuple[str, list[tarfile.TarInfo]]:
    with tarfile.open(archive, "r:gz") as package:
        members = package.getmembers()
    roots = {_member_parts(member.name)[0] for member in members}
    if len(roots) != 1:
        raise ValueError("sdist must contain exactly one top-level directory")
    return roots.pop(), members


def sdist_members(archive: Path) -> set[str]:
    """Return normalized sdist member names without the top-level directory."""
    root, members = _archive_layout(archive)
    normalized: set[str] = set()
    for member in members:
        parts = _member_parts(member.name)
        if parts[0] != root or len(parts) == 1:
            continue
        normalized.add(PurePosixPath(*parts[1:]).as_posix())
    return normalized


def _internal_member(relative: str) -> bool:
    parts = PurePosixPath(relative).parts
    return (
        any(part in _FORBIDDEN_PARTS for part in parts)
        or relative in _FORBIDDEN_FILES
        or relative == "docs/superpowers"
        or relative.startswith("docs/superpowers/")
    )


def _extract_regular_files(
    archive: Path, destination: Path, members: list[tarfile.TarInfo]
) -> list[str]:
    problems: list[str] = []
    with tarfile.open(archive, "r:gz") as package:
        for member in members:
            parts = _member_parts(member.name)
            relative_parts = parts[1:]
            if not relative_parts:
                continue
            output = destination.joinpath(*relative_parts)
            if member.isdir():
                output.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                problems.append(
                    f"unsupported archive member type: {PurePosixPath(*relative_parts)}"
                )
                continue
            source = package.extractfile(member)
            if source is None:
                problems.append(f"could not read archive member: {member.name}")
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            with source, output.open("wb") as target:
                shutil.copyfileobj(source, target)
    return problems


def check_sdist(archive: Path) -> list[str]:
    """Return release problems after structural and public-tree checks."""
    archive = archive.resolve()
    root, tar_members = _archive_layout(archive)
    members = sdist_members(archive)
    problems = [
        f"internal archive member: {member}"
        for member in sorted(members)
        if _internal_member(member)
    ]
    problems.extend(
        f"required archive member is missing: {member}"
        for member in sorted(_REQUIRED_MEMBERS.difference(members))
    )
    if problems:
        return problems

    with TemporaryDirectory(prefix="coursepulse-release-") as temporary:
        extracted_root = Path(temporary) / root
        extracted_root.mkdir()
        problems.extend(_extract_regular_files(archive, extracted_root, tar_members))
        if problems:
            return problems
        findings = scan_repository(extracted_root)
        problems.extend(
            f"public repository finding: {finding.path}:{finding.line}:{finding.rule}"
            for finding in findings
        )
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(extracted_root / "src")
        bootstrap = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from pathlib import Path;"
                    "from coursepulse.warehouse.build import build_warehouse;"
                    "p=Path('artifacts/coursepulse.duckdb');"
                    "r=build_warehouse(Path('data/demo'),p);"
                    "assert p.is_file() and r.student_courses > 0"
                ),
            ],
            cwd=extracted_root,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        if bootstrap.returncode:
            detail = (bootstrap.stderr or bootstrap.stdout).strip().splitlines()
            problems.append("clean sdist bootstrap failed" + (f": {detail[-1]}" if detail else ""))
    return problems


def _resolve_archive(argument: Path) -> Path:
    if argument.is_file():
        return argument
    archives = sorted(argument.glob("*.tar.gz"))
    if len(archives) != 1:
        raise ValueError("expected exactly one .tar.gz source distribution")
    return archives[0]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the sdist release check and return a shell-compatible exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="sdist archive or its directory")
    args = parser.parse_args(argv)
    try:
        archive = _resolve_archive(args.archive)
        problems = check_sdist(archive)
    except (OSError, tarfile.TarError, ValueError) as error:
        print(f"Source distribution check failed: {error}")
        return 1

    if problems:
        print(f"Source distribution check failed with {len(problems)} problem(s):")
        for problem in problems:
            print(problem)
        return 1

    print(f"Source distribution check passed: {archive.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
