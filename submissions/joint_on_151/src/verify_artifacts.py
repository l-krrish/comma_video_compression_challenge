#!/usr/bin/env python3
"""Verify pinned public archives match MANIFEST hashes (CPU, no GPU)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .paths import ARTIFACTS


def main() -> None:
    manifest = json.loads((ARTIFACTS / "MANIFEST.json").read_text())
    ok = True
    for name, meta in manifest["archives"].items():
        path = ARTIFACTS / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        size = path.stat().st_size
        match = digest == meta["sha256"] and size == meta["bytes"]
        print(f"{'OK' if match else 'FAIL'} {name} bytes={size} sha={digest[:16]}...")
        ok = ok and match
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
