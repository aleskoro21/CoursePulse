import hashlib
import zipfile
from pathlib import Path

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


def test_download_dataset_validates_before_replacing_destination(
    demo_data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as package:
        for csv_file in demo_data_dir.glob("*.csv"):
            package.write(csv_file, arcname=f"anonymisedData/{csv_file.name}")
    content = archive.read_bytes()
    expected = hashlib.sha256(content).hexdigest()
    destination = tmp_path / "raw"
    destination.mkdir()
    (destination / "previous.txt").write_text("keep until validation succeeds")

    monkeypatch.setattr(download.requests, "get", lambda *args, **kwargs: _Response(content))

    assert download_dataset(destination, "https://example.test/oulad.zip", expected) == destination
    assert not (destination / "previous.txt").exists()
    assert (destination / "studentInfo.csv").is_file()
