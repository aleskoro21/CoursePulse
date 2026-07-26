import subprocess
from pathlib import Path

from scripts.check_public_repo import main, scan_repository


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


def test_scanner_ignores_binary_and_own_fixture(tmp_path) -> None:
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n\x1a\nsystem prompt")
    fixture = tmp_path / "tests" / "test_public_repo.py"
    fixture.parent.mkdir()
    fixture.write_text("chatgpt", encoding="utf-8")

    assert scan_repository(tmp_path) == []


def test_current_repository_has_no_findings() -> None:
    repository_root = Path(__file__).resolve().parents[1]

    assert scan_repository(repository_root) == []
