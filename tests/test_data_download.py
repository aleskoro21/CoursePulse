import hashlib
import os
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

from coursepulse.data import download
from coursepulse.data.download import ChecksumError, download_dataset, verify_sha256


def test_verify_sha256_rejects_changed_file(tmp_path: Path) -> None:
    archive = tmp_path / "oulad.zip"
    archive.write_bytes(b"changed")

    with pytest.raises(ChecksumError, match="SHA-256"):
        verify_sha256(archive, "0" * 64)


class _Response:
    def __init__(self, content: bytes) -> None:
        self.content = content

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int):
        return iter([self.content[:chunk_size], self.content[chunk_size:]])

    def close(self) -> None:
        return None


def _dataset_archive(
    demo_data_dir: Path, *, missing_final_result: bool = False, unsafe_path: bool = False
) -> bytes:
    archive = BytesIO()
    with zipfile.ZipFile(archive, "w") as package:
        for csv_file in demo_data_dir.glob("*.csv"):
            if missing_final_result and csv_file.name == "studentInfo.csv":
                frame = pd.read_csv(csv_file).drop(columns=["final_result"])
                package.writestr(
                    f"anonymisedData/{csv_file.name}", frame.to_csv(index=False)
                )
            else:
                package.writestr(f"anonymisedData/{csv_file.name}", csv_file.read_bytes())
        if unsafe_path:
            package.writestr("../outside.csv", "must not escape")
    return archive.getvalue()


def _mock_download(monkeypatch: pytest.MonkeyPatch, content: bytes) -> str:
    monkeypatch.setattr(download.requests, "get", lambda *args, **kwargs: _Response(content))
    return hashlib.sha256(content).hexdigest()


def _old_destination(tmp_path: Path) -> Path:
    destination = tmp_path / "raw"
    destination.mkdir()
    (destination / "previous.txt").write_text("keep until validation succeeds")
    return destination


def test_download_dataset_validates_before_replacing_destination(
    demo_data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = _mock_download(monkeypatch, _dataset_archive(demo_data_dir))
    destination = _old_destination(tmp_path)

    assert download_dataset(destination, "https://example.test/oulad.zip", expected) == destination
    assert not (destination / "previous.txt").exists()
    assert (destination / "studentInfo.csv").is_file()
    assert destination.is_symlink()


def test_download_supports_relative_destination_paths(
    demo_data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    destination = Path("data/raw")
    expected = _mock_download(monkeypatch, _dataset_archive(demo_data_dir))

    assert download_dataset(destination, "https://example.test/oulad.zip", expected) == destination
    assert destination.is_symlink()
    assert (destination / "studentInfo.csv").is_file()
    assert os.readlink(destination).startswith(".raw.versions/")


def test_download_keeps_old_destination_after_checksum_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = _old_destination(tmp_path)
    _mock_download(monkeypatch, b"changed archive")

    with pytest.raises(ChecksumError):
        download_dataset(destination, "https://example.test/oulad.zip", "0" * 64)

    assert (destination / "previous.txt").read_text() == "keep until validation succeeds"
    assert not destination.is_symlink()


def test_download_keeps_old_destination_after_schema_failure(
    demo_data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = _old_destination(tmp_path)
    expected = _mock_download(
        monkeypatch, _dataset_archive(demo_data_dir, missing_final_result=True)
    )

    with pytest.raises(ValueError, match=r"studentInfo.csv.*final_result"):
        download_dataset(destination, "https://example.test/oulad.zip", expected)

    assert (destination / "previous.txt").read_text() == "keep until validation succeeds"
    assert not destination.is_symlink()


def test_download_rejects_zip_traversal_without_changing_destination(
    demo_data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = _old_destination(tmp_path)
    expected = _mock_download(monkeypatch, _dataset_archive(demo_data_dir, unsafe_path=True))

    with pytest.raises(download.DownloadError, match="unsafe path"):
        download_dataset(destination, "https://example.test/oulad.zip", expected)

    assert (destination / "previous.txt").read_text() == "keep until validation succeeds"
    assert not (tmp_path / "outside.csv").exists()
