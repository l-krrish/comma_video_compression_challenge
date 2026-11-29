#!/usr/bin/env python3
"""Submission inflater: restore packed (#152/#153) payloads if needed, then #151 decode.

Usage (called by inflate.sh):
  python inflate.py <archive_dir> <output_dir> <video_names_file>
"""
from __future__ import annotations

import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR_PR151 = HERE / "vendor" / "pr151"
VENDOR_PR153 = HERE / "vendor" / "pr153"


def _read_p(archive_dir: Path, scratch: Path) -> Path:
    """Return a path to archive.zip containing a BLK2-shaped `p` member."""
    zipped = archive_dir / "archive.zip"
    payload_path = archive_dir / "p"
    if zipped.is_file():
        with zipfile.ZipFile(zipped) as zf:
            data = zf.read("p")
    elif payload_path.is_file():
        data = payload_path.read_bytes()
    else:
        raise FileNotFoundError(f"neither archive.zip nor p in {archive_dir}")

    if data[:4] in (b"SMP3", b"SMP4"):
        sys.path.insert(0, str(VENDOR_PR153))
        import packing
        data = packing.decode(data)

    out = scratch / "archive.zip"
    info = zipfile.ZipInfo("p", date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_STORED
    info.create_system = 3
    info.external_attr = 27525120
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(info, data)
    return out


def main() -> None:
    if len(sys.argv) != 4:
        print("usage: inflate.py <archive_dir> <output_dir> <video_names_file>", file=sys.stderr)
        raise SystemExit(2)
    archive_dir, output_dir, names_file = map(Path, sys.argv[1:])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Delegate to vendored #151 inflater after optional lossless unpack.
    sys.path.insert(0, str(VENDOR_PR151))
    from canonical.inflate_canonical import inflate

    with tempfile.TemporaryDirectory() as scratch:
        archive_zip = _read_p(archive_dir, Path(scratch))
        for line in names_file.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            base = line.rsplit(".", 1)[0]
            if base != "0":
                raise SystemExit(f"unsupported public video: {line}")
            info = inflate(archive_zip, output_dir / f"{base}.raw")
            print({k: info[k] for k in ("token_sha", "hpac_sha") if k in info}, flush=True)


if __name__ == "__main__":
    main()
