import os
import subprocess
import tarfile
from pathlib import Path

import pytest

from scripts.check_public_repo import main, scan_repository
from scripts.check_release import check_sdist, sdist_members


def test_scanner_finds_prompt_export(tmp_path) -> None:
    (tmp_path / "notes.md").write_text("system prompt: secret", encoding="utf-8")

    findings = scan_repository(tmp_path)

    assert any(item.rule == "conversation-artifact" for item in findings)


def test_scanner_ignores_git_and_lockfile(tmp_path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("internal", encoding="utf-8")
    (tmp_path / "uv.lock").write_text("OpenAI package metadata", encoding="utf-8")

    assert scan_repository(tmp_path) == []


def test_scanner_only_checks_tracked_files_in_git_repository(tmp_path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    tracked = tmp_path / "tracked.md"
    tracked.write_text("exported conversation", encoding="utf-8")
    (tmp_path / "untracked.md").write_text("system prompt", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", tracked.name], check=True)

    findings = scan_repository(tmp_path)

    assert [item.path for item in findings] == ["tracked.md"]


def test_scanner_redacts_secret_value(tmp_path) -> None:
    secret_value = "do-not-print-this-value"
    (tmp_path / "settings.py").write_text(f'api_key = "{secret_value}"\n', encoding="utf-8")

    findings = scan_repository(tmp_path)

    assert len(findings) == 1
    assert findings[0].rule == "secret"
    assert secret_value not in findings[0].excerpt


def test_cli_never_prints_secret_value(tmp_path, capsys) -> None:
    secret_value = "do-not-print-this-value"
    (tmp_path / "settings.py").write_text(f'token = "{secret_value}"\n', encoding="utf-8")

    exit_code = main([str(tmp_path)])

    assert exit_code == 1
    assert secret_value not in capsys.readouterr().out


def test_scanner_finds_working_document_by_path(tmp_path) -> None:
    document = tmp_path / "docs" / "superpowers" / "plan.md"
    document.parent.mkdir(parents=True)
    document.write_text("ordinary text", encoding="utf-8")

    findings = scan_repository(tmp_path)

    assert len(findings) == 1
    assert findings[0].rule == "working-document"


def test_scanner_finds_sdd_working_document_by_path(tmp_path) -> None:
    document = tmp_path / ".superpowers" / "sdd" / "report.md"
    document.parent.mkdir(parents=True)
    document.write_text("ordinary text", encoding="utf-8")

    findings = scan_repository(tmp_path)

    assert len(findings) == 1
    assert findings[0].rule == "working-document"


def test_scanner_ignores_binary_and_own_fixture(tmp_path) -> None:
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n\x1a\nsystem prompt")
    fixture = tmp_path / "tests" / "test_public_repo.py"
    fixture.parent.mkdir()
    fixture.write_text("chatgpt", encoding="utf-8")

    assert scan_repository(tmp_path) == []


def _track(repository: Path, *paths: Path) -> None:
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "add",
            *(str(path.relative_to(repository)) for path in paths),
        ],
        check=True,
    )


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX symlinks")
def test_scanner_reads_dangling_symlink_target_without_following(tmp_path) -> None:
    link = tmp_path / "dangling"
    link.symlink_to("/Users/reviewer/missing-file")
    _track(tmp_path, link)

    findings = scan_repository(tmp_path)

    assert [(item.path, item.rule) for item in findings] == [("dangling", "local-path")]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX symlinks")
def test_scanner_checks_target_text_for_binary_named_symlink(tmp_path) -> None:
    link = tmp_path / "image.png"
    link.symlink_to("/Users/reviewer/missing-image")
    _track(tmp_path, link)

    findings = scan_repository(tmp_path)

    assert [(item.path, item.rule) for item in findings] == [("image.png", "local-path")]


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX symlinks")
def test_scanner_does_not_read_existing_external_symlink(tmp_path) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    external = tmp_path / "outside.txt"
    external.write_text("ghp_" + "a" * 36, encoding="utf-8")
    link = repository / "outside"
    link.symlink_to(external)
    _track(repository, link)

    assert scan_repository(repository) == []


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX device symlinks")
def test_scanner_does_not_open_device_like_symlink_target(tmp_path) -> None:
    link = tmp_path / "device"
    link.symlink_to("/dev/zero")
    _track(tmp_path, link)

    assert scan_repository(tmp_path) == []


@pytest.mark.parametrize(
    "content",
    [
        "COURSEPULSE_API_KEY=unquoted-secret-value-123",
        '"client_secret": "json-secret-value-123"',
        "access_token: yaml-secret-value-123",
        "Authorization: Bearer abcdefghijklmnopqrstuvwxyz.123456",
        "-----BEGIN PRIVATE KEY-----",
        "ghp_" + "a" * 36,
    ],
)
def test_scanner_finds_high_confidence_secret_formats(tmp_path, content) -> None:
    (tmp_path / "settings.txt").write_text(content, encoding="utf-8")

    findings = scan_repository(tmp_path)

    assert len(findings) == 1
    assert findings[0].rule == "secret"
    assert content not in findings[0].excerpt


@pytest.mark.parametrize(
    "content",
    [
        "token_count = 3",
        "token = None",
        'api_key = os.getenv("API_KEY")',
        '"client_secret": "<redacted>"',
        "Authorization: Bearer example-token",
        "ghp_example",
        "A token describes one parser item.",
    ],
)
def test_scanner_ignores_secret_placeholders_and_generic_words(tmp_path, content) -> None:
    (tmp_path / "documentation.txt").write_text(content, encoding="utf-8")

    assert scan_repository(tmp_path) == []


def test_built_sdist_contains_release_checks_and_no_internal_files(tmp_path) -> None:
    repository_root = Path(__file__).resolve().parents[1]
    subprocess.run(
        ["uv", "build", "--sdist", "--out-dir", str(tmp_path)],
        cwd=repository_root,
        check=True,
    )
    archive = next(tmp_path.glob("*.tar.gz"))

    members = sdist_members(archive)

    assert "scripts/check_public_repo.py" in members
    assert "scripts/check_release.py" in members
    assert check_sdist(archive) == []


def test_release_check_rejects_internal_sdist_member(tmp_path) -> None:
    archive = tmp_path / "coursepulse-0.1.0.tar.gz"
    payload = tmp_path / "payload"
    internal = payload / "coursepulse-0.1.0" / ".superpowers" / "report.md"
    internal.parent.mkdir(parents=True)
    internal.write_text("private notes", encoding="utf-8")
    with tarfile.open(archive, "w:gz") as package:
        package.add(payload / "coursepulse-0.1.0", arcname="coursepulse-0.1.0")

    problems = check_sdist(archive)

    assert any("internal archive member" in problem for problem in problems)


def test_current_repository_has_no_findings() -> None:
    repository_root = Path(__file__).resolve().parents[1]

    assert scan_repository(repository_root) == []
