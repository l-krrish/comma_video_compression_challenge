#!/usr/bin/env python3
"""Copy / resume optimization state for Colab Drive sessions.

Usage:
  python -m submissions.joint_on_151.src.checkpoint init --from artifacts/archive_pr151.zip
  python -m submissions.joint_on_151.src.checkpoint sync --src checkpoints/run --dst /content/drive/.../run
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .paths import ARCHIVE_PR151, CHECKPOINTS, SUB
from .extract_state import extract


def init_run(archive: Path, out: Path) -> None:
    out = Path(out)
    if out.exists() and (out / "meta.json").exists():
        print(f"resume: existing state at {out}")
        return
    print(f"extracting {archive} -> {out}")
    extract(archive, out)
    # Seed pareto log
    log = CHECKPOINTS / "pareto.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    if not log.exists():
        log.write_text("")


def sync(src: Path, dst: Path) -> None:
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("state.pt", "tokens.u8", "meta.json", "archive_blk2.zip",
                 "last_cycle.json", "last_hop.json", "carrier_refit.json", "map_search.json"):
        p = src / name
        if p.exists():
            shutil.copy2(p, dst / name)
            print("copied", name)
    # costs can be large; copy if present
    for p in src.glob("costs_*.npy"):
        shutil.copy2(p, dst / p.name)
        print("copied", p.name)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--from", dest="archive", type=Path, default=ARCHIVE_PR151)
    p_init.add_argument("--out", type=Path, default=CHECKPOINTS / "run")

    p_sync = sub.add_parser("sync")
    p_sync.add_argument("--src", type=Path, default=CHECKPOINTS / "run")
    p_sync.add_argument("--dst", type=Path, required=True)

    args = ap.parse_args(argv)
    if args.cmd == "init":
        init_run(args.archive, args.out)
    elif args.cmd == "sync":
        sync(args.src, args.dst)


if __name__ == "__main__":
    main()
