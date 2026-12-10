#!/usr/bin/env python3
"""Fail when files, archives, or Git-tracked content contain a game ROM.

The project never distributes ROMs. This check needs no ROM: it recognizes the
NES/FDS file signatures, ROM file extensions, and the SHA-256 fingerprints of
the supported ROM, including its header-less PRG/CHR payload. ZIP, gzip, and
tar archives are searched recursively.
"""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tarfile
from typing import Iterable, Iterator, NamedTuple
import zipfile
import zlib

# SHA-256 of supported ROMs: the complete iNES file and its PRG+CHR payload
# without the 16-byte header. Hashes identify a ROM without containing it.
KNOWN_ROM_SHA256 = {
    "f61548fdf1670cffefcc4f0b7bdcdd9eaba0c226e3b74f8666071496988248de": (
        "Super Mario Bros. (World) iNES ROM"
    ),
    "fcb6a0ef3a20c19b356005fbb21dc8009563b1cb5a9aaebc8e9386b4a8c5912e": (
        "Super Mario Bros. (World) PRG/CHR payload"
    ),
}
ROM_SIGNATURES = {b"NES\x1a": "iNES/NES 2.0 header", b"FDS\x1a": "FDS disk header"}
ROM_SUFFIXES = frozenset({".nes", ".fds", ".unf", ".unif"})
MAX_DEPTH = 8
MAX_MEMBER_BYTES = 256 * 1024 * 1024


class Finding(NamedTuple):
    location: str
    reason: str

    def __str__(self) -> str:
        return f"{self.location}: {self.reason}"


def _members(data: bytes) -> Iterator[tuple[str, bytes]]:
    if data[:2] == b"\x1f\x8b":
        try:
            decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
            payload = decompressor.decompress(data, MAX_MEMBER_BYTES)
        except (OSError, EOFError, zlib.error):
            payload = b""
        if payload:
            yield "<gunzip>", payload
    if data[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                for info in archive.infolist():
                    if not info.is_dir() and info.file_size <= MAX_MEMBER_BYTES:
                        yield info.filename, archive.read(info)
        except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError):
            pass
    if len(data) > 262 and data[257:262] == b"ustar":
        try:
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                for member in archive.getmembers():
                    if member.isfile() and member.size <= MAX_MEMBER_BYTES:
                        handle = archive.extractfile(member)
                        if handle is not None:
                            yield member.name, handle.read()
        except (tarfile.TarError, OSError):
            pass


def scan_bytes(data: bytes, location: str, depth: int = 0) -> list[Finding]:
    """Return ROM findings for one payload and any archive members inside it."""
    findings: list[Finding] = []
    member_name = location.rsplit("!", 1)[-1]
    if Path(member_name).suffix.lower() in ROM_SUFFIXES:
        findings.append(Finding(location, "ROM file extension"))
    for signature, label in ROM_SIGNATURES.items():
        if data.startswith(signature):
            findings.append(Finding(location, label))
    digest = hashlib.sha256(data).hexdigest()
    if digest in KNOWN_ROM_SHA256:
        findings.append(Finding(location, f"matches {KNOWN_ROM_SHA256[digest]}"))
    if depth < MAX_DEPTH:
        for name, payload in _members(data):
            findings.extend(scan_bytes(payload, f"{location}!{name}", depth + 1))
    return findings


def scan_paths(paths: Iterable[str | Path]) -> list[Finding]:
    """Scan files and directories recursively."""
    findings: list[Finding] = []
    for raw in paths:
        path = Path(raw)
        files = sorted(item for item in path.rglob("*") if item.is_file()) if path.is_dir() else [path]
        for item in files:
            if item.is_symlink():
                continue
            findings.extend(scan_bytes(item.read_bytes(), str(item)))
    return findings


def git_tracked_files(root: Path) -> list[Path]:
    output = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True
    ).stdout
    names = [name for name in output.decode("utf-8").split("\0") if name]
    return [root / name for name in names if (root / name).is_file()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="files or directories to scan")
    parser.add_argument(
        "--git-tracked",
        type=Path,
        metavar="REPO",
        help="also scan every file tracked by Git in REPO",
    )
    args = parser.parse_args(argv)
    targets: list[Path] = list(args.paths)
    if args.git_tracked is not None:
        targets.extend(git_tracked_files(args.git_tracked.resolve()))
    if not targets:
        parser.error("give paths to scan or --git-tracked REPO")
    for target in targets:
        if not target.exists():
            parser.error(f"path does not exist: {target}")
    findings = scan_paths(targets)
    if findings:
        print("ROM content found; ROMs must never be committed or published:", file=sys.stderr)
        for finding in findings:
            print(f"  {finding}", file=sys.stderr)
        return 1
    print(f"No ROM content found in {len(targets)} path(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
