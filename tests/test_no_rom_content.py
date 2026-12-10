"""The project must never commit or publish a game ROM.

These tests use synthetic payloads only: a fake header plus random bytes.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import tarfile
import zipfile

import pytest

from env_supermariobrosnes_turbo_emu.roms import EXPECTED_SMB_ROM_SHA256

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


scanner = _load("check_no_rom_content", ROOT / "scripts" / "check_no_rom_content.py")

FAKE_ROM = b"NES\x1a" + bytes(12) + os.urandom(4096)


def _zip(name: str, data: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, data)
    return buffer.getvalue()


def _tar_gz(name: str, data: bytes) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_git_tracked_files_contain_no_rom() -> None:
    files = scanner.git_tracked_files(ROOT)
    assert files
    assert scanner.scan_paths(files) == []


def test_scanner_knows_the_supported_rom_fingerprint() -> None:
    assert EXPECTED_SMB_ROM_SHA256 in scanner.KNOWN_ROM_SHA256


@pytest.mark.parametrize(
    ("label", "payload"),
    [
        ("plain.bin", FAKE_ROM),
        ("bundle.zip", _zip("assets/game.dat", FAKE_ROM)),
        ("double.zip", _zip("inner.zip", _zip("x/y.dat", FAKE_ROM))),
        ("payload.gz", gzip.compress(FAKE_ROM)),
        ("evidence.tar.gz", _tar_gz("bundle/assets.bin", FAKE_ROM)),
        ("wheel.whl", _zip("pkg/data/rom.dat", gzip.compress(FAKE_ROM))),
    ],
)
def test_scanner_finds_rom_headers_even_when_renamed_or_archived(
    label: str, payload: bytes
) -> None:
    findings = scanner.scan_bytes(payload, label)
    assert any("iNES" in finding.reason for finding in findings), findings


def test_scanner_finds_header_less_rom_by_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = os.urandom(4096)
    monkeypatch.setitem(
        scanner.KNOWN_ROM_SHA256, hashlib.sha256(payload).hexdigest(), "test ROM"
    )
    findings = scanner.scan_bytes(_tar_gz("x/chunk.bin", payload), "evidence.tar.gz")
    assert [finding.reason for finding in findings] == ["matches test ROM"]


def test_scanner_flags_rom_file_extensions_inside_archives() -> None:
    findings = scanner.scan_bytes(_zip("roms/game.NES", b"not a header"), "bundle.zip")
    assert [finding.reason for finding in findings] == ["ROM file extension"]


def test_scanner_accepts_clean_content(tmp_path: Path) -> None:
    (tmp_path / "report.json").write_text('{"rom_sha256": "%s"}' % EXPECTED_SMB_ROM_SHA256)
    (tmp_path / "archive.zip").write_bytes(_zip("trace.json", b"{}"))
    assert scanner.scan_paths([tmp_path]) == []
    assert scanner.main([str(tmp_path)]) == 0


def test_scanner_cli_fails_on_rom_content(tmp_path: Path) -> None:
    (tmp_path / "receipt").mkdir()
    (tmp_path / "receipt" / "assets.tar.gz").write_bytes(_tar_gz("a.bin", FAKE_ROM))
    assert scanner.main([str(tmp_path / "receipt")]) == 1


def test_release_audits_check_distribution_contents(tmp_path: Path) -> None:
    release_build = _load(
        "release_build",
        ROOT / ".agents" / "skills" / "mario-emu_build-release" / "scripts" / "release_build.py",
    )
    wheel = tmp_path / "pkg-1.0-cp39-abi3-any.whl"
    wheel.write_bytes(_zip("pkg/data/states.dat", FAKE_ROM))
    assert release_build.rom_content_findings(wheel)
    sdist = tmp_path / "pkg-1.0.tar.gz"
    sdist.write_bytes(_tar_gz("pkg-1.0/tests/fixture.bin", FAKE_ROM))
    assert release_build.rom_content_findings(sdist)


def test_benchmark_staging_refuses_rom_content(tmp_path: Path) -> None:
    benchmark = _load(
        "benchmark_release",
        ROOT
        / ".agents"
        / "skills"
        / "mario-emu_benchmark-latest-release"
        / "scripts"
        / "benchmark_release.py",
    )
    (tmp_path / "evidence.tar.gz").write_bytes(_tar_gz("bundle/x.bin", FAKE_ROM))
    assert benchmark._rom_content_findings(tmp_path)


def test_release_workflow_scans_evidence_before_upload() -> None:
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    for directory in ("feature-smoke", "parity-receipt"):
        check = workflow.index(f"python scripts/check_no_rom_content.py {directory}")
        upload = workflow.index(f"path: {directory}/")
        assert check < upload
