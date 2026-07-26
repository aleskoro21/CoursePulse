"""Download the official OULAD archive without exposing partial datasets."""

import ctypes
import hashlib
import os
import shutil
import sys
import tempfile
import uuid
import zipfile
from pathlib import Path

import requests

from coursepulse.data.validate import REQUIRED_COLUMNS, validate_oulad

OULAD_URL = "https://schools.stem.open.ac.uk/cdn/files/anonymisedData.zip"
OULAD_SHA256 = "90dda45037939953f979072fa70a809ebe07e90ec783c408762af7698a3825ec"
_CHUNK_SIZE = 1024 * 1024


class DownloadError(RuntimeError):
    """Raised when the official archive cannot be downloaded or unpacked."""


class ChecksumError(DownloadError):
    """Raised when the downloaded archive differs from the verified source."""


def verify_sha256(archive: Path, expected: str) -> None:
    """Stream *archive* and compare its SHA-256 digest with *expected*."""
    digest = hashlib.sha256()
    with Path(archive).open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual.lower() != expected.lower():
        raise ChecksumError(
            f"SHA-256 mismatch for {archive}: expected {expected.lower()}, got {actual}"
        )


def _safe_extract(archive: Path, directory: Path) -> None:
    try:
        with zipfile.ZipFile(archive) as package:
            for member in package.infolist():
                member_path = Path(member.filename)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise DownloadError(f"Archive contains an unsafe path: {member.filename}")
            package.extractall(directory)
    except zipfile.BadZipFile as error:
        raise DownloadError(f"Downloaded file is not a valid ZIP archive: {archive}") from error


def _find_dataset_root(extracted: Path) -> Path:
    candidates = [extracted]
    candidates.extend(path for path in extracted.rglob("*") if path.is_dir())
    matches = [
        candidate
        for candidate in candidates
        if all((candidate / filename).is_file() for filename in REQUIRED_COLUMNS)
    ]
    if len(matches) != 1:
        raise DownloadError("Archive does not contain one complete OULAD CSV directory")
    return matches[0]


def _atomic_exchange(first: Path, second: Path) -> None:
    """Exchange two visible paths without an intermediate missing path.

    macOS provides ``renamex_np(RENAME_SWAP)`` and Linux exposes
    ``renameat2(RENAME_EXCHANGE)``. Other POSIX platforms fail before a direct
    destination directory is changed because ``os.replace`` cannot atomically
    replace a non-empty directory with a symlink.
    """
    library = ctypes.CDLL(None, use_errno=True)
    first_name = os.fsencode(first)
    second_name = os.fsencode(second)
    if sys.platform == "darwin":
        try:
            exchange = library.renamex_np
        except AttributeError as error:
            raise DownloadError(
                "This macOS runtime does not support atomic dataset migration"
            ) from error
        exchange.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        exchange.restype = ctypes.c_int
        result = exchange(first_name, second_name, 0x00000002)
    elif sys.platform.startswith("linux"):
        try:
            exchange = library.renameat2
        except AttributeError as error:
            raise DownloadError(
                "This Linux runtime does not support atomic dataset migration"
            ) from error
        exchange.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        exchange.restype = ctypes.c_int
        result = exchange(-100, first_name, -100, second_name, 0x00000002)
    else:
        raise DownloadError(
            "Atomic migration of an existing directory requires macOS or Linux "
            "rename exchange support"
        )
    if result != 0:
        error_number = ctypes.get_errno()
        raise DownloadError(
            f"Could not atomically migrate existing dataset: {os.strerror(error_number)}"
        )


def _new_pointer(destination: Path, version: Path) -> Path:
    pointer = destination.parent / f".{destination.name}-pointer-{uuid.uuid4().hex}"
    version_target = os.path.relpath(version, start=destination.parent)
    os.symlink(version_target, pointer, target_is_directory=True)
    return pointer


def _install_dataset(staged: Path, destination: Path) -> None:
    """Install a versioned dataset and atomically swap the visible pointer."""
    versions = destination.parent / f".{destination.name}.versions"
    versions.mkdir(parents=True, exist_ok=True)
    version = versions / uuid.uuid4().hex
    os.replace(staged, version)
    pointer = _new_pointer(destination, version)

    try:
        if destination.is_symlink() or not destination.exists():
            os.replace(pointer, destination)
            return
        if not destination.is_dir():
            raise DownloadError(f"Dataset destination is not a directory: {destination}")

        _atomic_exchange(destination, pointer)
        legacy = versions / f"legacy-{uuid.uuid4().hex}"
        os.replace(pointer, legacy)
    except OSError as error:
        raise DownloadError(f"Could not install validated dataset: {error}") from error
    finally:
        if pointer.is_symlink():
            pointer.unlink()


def download_dataset(destination: Path, url: str, sha256: str) -> Path:
    """Download, verify, validate, and atomically place an OULAD dataset."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    archive_path: Path | None = None
    extraction_path: Path | None = None
    response: requests.Response | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=".zip", prefix=f".{target.name}-", dir=target.parent, delete=False
        ) as archive:
            archive_path = Path(archive.name)
            try:
                response = requests.get(url, stream=True, timeout=60)
                response.raise_for_status()
                for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                    if chunk:
                        archive.write(chunk)
            except requests.RequestException as error:
                raise DownloadError(
                    f"Could not download OULAD archive from {url}: {error}"
                ) from error
            finally:
                if response is not None:
                    response.close()

        verify_sha256(archive_path, sha256)
        extraction_path = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
        _safe_extract(archive_path, extraction_path)
        dataset_root = _find_dataset_root(extraction_path)
        validate_oulad(dataset_root)
        _install_dataset(dataset_root, target)
        return target
    finally:
        if archive_path is not None:
            archive_path.unlink(missing_ok=True)
        if extraction_path is not None and extraction_path.exists():
            shutil.rmtree(extraction_path)
