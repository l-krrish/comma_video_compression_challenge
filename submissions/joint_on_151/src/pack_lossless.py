#!/usr/bin/env python3
"""Apply #152/#153 lossless packing to a #151-shaped BLK2 archive.zip.

Uses vendor/pr153 packing.encode (SMP4 = #152 layout + #153 CGA2 carrier).

Usage:
  python -m submissions.joint_on_151.src.pack_lossless \
      --input checkpoints/.../archive_blk2.zip \
      --out submissions/joint_on_151/archive.zip
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

from .paths import ARCHIVE_PR151, ARCHIVE_PR152, ARCHIVE_PR153, PR153, SUB


def read_p(path: Path) -> bytes:
    with zipfile.ZipFile(path) as zf:
        if zf.namelist() != ["p"]:
            raise ValueError(f"unexpected members in {path}: {zf.namelist()}")
        return zf.read("p")


def write_p(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    info = zipfile.ZipInfo("p", date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_STORED
    info.external_attr = 0o600 << 16
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(info, payload)


def pack_blk2(blk2_archive: Path, out: Path) -> dict:
    sys.path.insert(0, str(PR153))
    import packing

    source = read_p(blk2_archive)
    if source[:4] != b"BLK2":
        # Already packed? re-decode then re-encode for safety.
        if source[:4] in (b"SMP3", b"SMP4"):
            source = packing.decode(source)
        else:
            raise ValueError(f"unexpected magic {source[:4]!r}")
    packed = packing.encode(source)
    # Round-trip check against component hashes of the BLK2 source.
    restored = packing.decode(packed)
    if packing.component_hashes(restored) != packing.component_hashes(source):
        raise RuntimeError("lossless pack round-trip failed")
    write_p(out, packed)
    return {
        "out": str(out),
        "archive_bytes": out.stat().st_size,
        "archive_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "input_bytes": blk2_archive.stat().st_size,
        "saved_bytes": blk2_archive.stat().st_size - out.stat().st_size,
        "pr153_reference_sha256": hashlib.sha256(ARCHIVE_PR153.read_bytes()).hexdigest()
        if ARCHIVE_PR153.exists() else None,
    }


def pack_from_baselines(out: Path) -> dict:
    """Reproduce #153 exactly from public #151+#152 archives (sanity check)."""
    sys.path.insert(0, str(PR153))
    import build_from_baselines
    # Call the module's main logic
    from pathlib import Path as P
    import carrier_joint
    import packing

    source = read_p(ARCHIVE_PR151)
    _, parts, _ = packing.split(source)
    previous = read_p(ARCHIVE_PR152)
    magic, nh, nr, nc, table, reserved = packing.HEADER.unpack_from(previous)
    if magic != b"SMP3":
        raise ValueError("PR152 reference must be SMP3")
    start = packing.HEADER.size + nh + nr
    carrier = carrier_joint.encode(parts[2], fraction=5, prior_bits=10)
    payload = (packing.HEADER.pack(b"SMP4", nh, nr, len(carrier), table, reserved)
               + previous[packing.HEADER.size:start] + carrier + previous[start + nc:])
    write_p(out, payload)
    result = {
        "out": str(out),
        "archive_bytes": out.stat().st_size,
        "archive_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "matches_pr153": hashlib.sha256(out.read_bytes()).hexdigest()
        == hashlib.sha256(ARCHIVE_PR153.read_bytes()).hexdigest(),
    }
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=None, help="BLK2 archive.zip to pack")
    ap.add_argument("--from-baselines", action="store_true", help="rebuild #153 from #151+#152")
    ap.add_argument("--out", type=Path, default=SUB / "archive.zip")
    args = ap.parse_args(argv)

    if args.from_baselines:
        result = pack_from_baselines(args.out)
    else:
        if args.input is None:
            raise SystemExit("--input BLK2 archive required (or pass --from-baselines)")
        result = pack_blk2(args.input, args.out)
    print(json.dumps(result, indent=2))
    (args.out.with_suffix(".pack.json")).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
