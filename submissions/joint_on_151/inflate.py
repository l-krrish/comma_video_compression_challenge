#!/usr/bin/env python3
"""Restore the #151-format (BLK2) payload from the submitted archive.

Usage (called by inflate.sh):
  python inflate.py <archive_dir> <restored_dir>

<archive_dir> holds the zip member `p` (or archive.zip). If `p` is packed with the #152/#153 lossless
layout (SMP3/SMP4), it is unpacked to BLK2. The result is written to <restored_dir>/p, which
vendor/pr151/inflate.sh then decodes. This step needs no GPU and imports none of #151's runtime.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR_PR153 = HERE / "vendor" / "pr153"


def read_payload(archive_dir: Path) -> bytes:
    zipped = archive_dir / "archive.zip"
    member = archive_dir / "p"
    if member.is_file():
        return member.read_bytes()
    if zipped.is_file():
        with zipfile.ZipFile(zipped) as zf:
            return zf.read("p")
    raise FileNotFoundError(f"neither p nor archive.zip in {archive_dir}")


def restore(data: bytes) -> bytes:
    if data[:4] in (b"SMP3", b"SMP4"):
        sys.path.insert(0, str(VENDOR_PR153))
        import packing
        data = packing.decode(data)
    if data[:4] != b"BLK2":
        raise ValueError(f"unexpected payload magic {data[:4]!r}")
    return data


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: inflate.py <archive_dir> <restored_dir>")
    archive_dir, restored_dir = map(Path, sys.argv[1:])
    restored_dir.mkdir(parents=True, exist_ok=True)
    (restored_dir / "p").write_bytes(restore(read_payload(archive_dir)))


if __name__ == "__main__":
    main()
