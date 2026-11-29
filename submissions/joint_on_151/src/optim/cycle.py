#!/usr/bin/env python3
"""One joint cycle on the #151 state:

  1) dump exact per-pixel costs under current tokens
  2) byte-priced map search
  3) carrier Gauss-Newton refit (+ free gray/amplitude)
  4) optional re-encode + score

Usage (Colab T4, one session):
  python -m submissions.joint_on_151.src.optim.cycle \
      --state checkpoints/run --targets checkpoints/targets_dali.pt \
      --frames 0:600 --encode --score
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..paths import CHECKPOINTS, EVAL_H, EVAL_W, N_PAIRS
from ..token_cost import load_state, _probability_loop
from ..encode_tokens import encode, splice_archive
from ..native_libs import ensure_libs
from ..render import render_frames
from ..score_fast import score_tensors
from .map_search import search
from .carrier_refit import refit


def run_cycle(state_dir: Path, targets_path: Path, frames: str, rounds: int, k: int,
              encode_archive: bool, do_score: bool, log_path: Path,
              carrier_refit: bool = False) -> dict:
    a, b = map(int, frames.split(":"))
    state_dir = Path(state_dir)
    state = load_state(state_dir)
    targets = torch.load(targets_path, weights_only=False, map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    libs = ensure_libs()
    t0 = time.time()
    record = {"step": "cycle", "frames": frames, "t0": t0}

    # 1) costs
    print("=== cycle: token costs ===", flush=True)
    bits, dump = _probability_loop(state, state["tokens"], device, b, dump_range=(a, b))
    costs_path = state_dir / f"costs_{a}_{b}.npy"
    np.save(costs_path, dump.reshape(b - a, 5, EVAL_H, EVAL_W))
    record["cost_bits_sum"] = float(bits[a:b].sum())
    record["costs"] = str(costs_path)

    # 2) map search
    print("=== cycle: map search ===", flush=True)
    tokens, search_meta = search(state, targets, dump.reshape(b - a, 5, EVAL_H, EVAL_W),
                                 a, b, rounds, k, state_dir)
    state["tokens"] = tokens
    record["search"] = {k: search_meta[k] for k in ("total_accepted", "seconds")}

    # persist mid-cycle
    tok = state["tokens"]
    bare = {k: v for k, v in state.items() if k != "tokens"}
    torch.save(bare, state_dir / "state.pt")
    tok.tofile(state_dir / "tokens.u8")

    # 3) carrier refit (opt-in). NOT serialized yet: splice_archive only replaces the token stream,
    # and the #151 decoder hardcodes gray=127.5, so refit coefficients/gray/amplitude would be
    # scored here but absent from archive_blk2.zip -> score would not match evaluate.sh.
    if carrier_refit:
        print("=== cycle: carrier refit (WARNING: not written to the archive) ===", flush=True)
        state = load_state(state_dir)
        cref = refit(state, targets, steps=8, polish=1, retune_constants=True)
        bare = {k: v for k, v in state.items() if k != "tokens"}
        torch.save(bare, state_dir / "state.pt")
        state["tokens"].tofile(state_dir / "tokens.u8")
        record["carrier"] = {k: cref[k] for k in ("gray", "amplitude")}
        record["carrier_serialized"] = False

    # 4) encode + score
    archive_bytes = None
    if encode_archive:
        print("=== cycle: encode tokens ===", flush=True)
        state = load_state(state_dir)
        stream = encode(state, state["tokens"], libs["encoder"], frames=N_PAIRS)
        archive = splice_archive(state, stream)
        out_zip = state_dir / "archive_blk2.zip"
        out_zip.write_bytes(archive)
        archive_bytes = len(archive)
        record["stream_bytes"] = len(stream)
        record["archive_blk2_bytes"] = archive_bytes
        record["archive_blk2"] = str(out_zip)

    if do_score:
        print("=== cycle: score ===", flush=True)
        state = load_state(state_dir)
        frames_t = render_frames(state)
        if archive_bytes is None:
            # estimate from previous payload length delta on stream only
            archive_bytes = len(state["payload"]) + 30
        result = score_tensors(frames_t, targets, archive_bytes, device)
        record["score"] = result
        print(json.dumps(result, indent=2), flush=True)

    record["seconds"] = time.time() - t0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as f:
        f.write(json.dumps(record) + "\n")
    (state_dir / "last_cycle.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", type=Path, default=CHECKPOINTS / "run")
    ap.add_argument("--targets", type=Path, default=CHECKPOINTS / "targets_dali.pt")
    ap.add_argument("--frames", default="0:600")
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--encode", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--log", type=Path, default=CHECKPOINTS / "pareto.jsonl")
    ap.add_argument("--carrier-refit", action="store_true",
                    help="experimental: refit carrier (results are NOT written to the archive yet)")
    args = ap.parse_args(argv)
    run_cycle(args.state, args.targets, args.frames, args.rounds, args.k,
              args.encode, args.score, args.log, carrier_refit=args.carrier_refit)


if __name__ == "__main__":
    main()
