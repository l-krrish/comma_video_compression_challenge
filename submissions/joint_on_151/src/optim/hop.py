#!/usr/bin/env python3
"""One renderer hop: large renderer move -> full map re-search -> carrier refit.

The hop perturbs renderer parameters (int4-ish codes / fp16 tensors) with a large
step, then re-runs map search + carrier refit so maps re-adapt to the new renderer
(the #146 insight: small renderer moves always lose; large+research wins).

Usage:
  python -m submissions.joint_on_151.src.optim.hop \
      --state checkpoints/run --targets checkpoints/targets_dali.pt \
      --encode --score
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from ..paths import CHECKPOINTS
from ..token_cost import load_state
from .cycle import run_cycle


def perturb_renderer(state: dict, scale: float = 0.5, seed: int = 0) -> dict:
    """Apply a large discrete-ish move to renderer tensors (in place)."""
    g = torch.Generator().manual_seed(seed)
    moved = []
    for name, tensor in list(state["renderer"].items()):
        if not torch.is_floating_point(tensor):
            continue
        if tensor.numel() < 8:
            continue
        # Move a random subset of entries by ~scale * local std.
        t = tensor.clone()
        flat = t.view(-1)
        n = flat.numel()
        k = max(1, n // 64)
        idx = torch.randperm(n, generator=g)[:k]
        std = flat.std().clamp_min(1e-3)
        noise = torch.randn(k, generator=g) * (scale * std)
        flat[idx] = flat[idx] + noise
        # Snap fp16 storage if that was the original dtype.
        if tensor.dtype == torch.float16:
            flat = flat.half().float()
            t = flat.view_as(t).half()
        else:
            t = flat.view_as(t)
        state["renderer"][name] = t
        moved.append({"name": name, "k": k, "std": float(std)})
    return {"moved": moved, "scale": scale, "seed": seed}


def run_hop(state_dir: Path, targets_path: Path, frames: str, rounds: int, k: int,
            scale: float, seed: int, encode_archive: bool, do_score: bool, log_path: Path) -> dict:
    # Guard: renderer weights are not serialized (splice_archive reuses #151's compressed models),
    # and the perturbed renderer is saved to state.pt before any score check. Running this would
    # score a renderer the archive does not contain and could irreversibly degrade the run state.
    raise SystemExit(
        "hop disabled: renderer changes are not written to the archive yet, and state.pt is "
        "overwritten before the score is checked. Implement renderer serialization + accept/reject first."
    )
    state_dir = Path(state_dir)
    state = load_state(state_dir)
    t0 = time.time()
    print("=== hop: renderer perturb ===", flush=True)
    move = perturb_renderer(state, scale=scale, seed=seed)
    tok = state["tokens"]
    bare = {k: v for k, v in state.items() if k != "tokens"}
    torch.save(bare, state_dir / "state.pt")
    tok.tofile(state_dir / "tokens.u8")
    (state_dir / "last_hop_perturb.json").write_text(json.dumps(move, indent=2) + "\n")

    # Reuse a full cycle for map search + carrier refit + optional encode/score.
    record = run_cycle(state_dir, targets_path, frames, rounds, k, encode_archive, do_score, log_path)
    record["step"] = "hop"
    record["perturb"] = move
    record["hop_seconds"] = time.time() - t0
    (state_dir / "last_hop.json").write_text(json.dumps(record, indent=2) + "\n")
    with log_path.open("a") as f:
        f.write(json.dumps(record) + "\n")
    return record


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", type=Path, default=CHECKPOINTS / "run")
    ap.add_argument("--targets", type=Path, default=CHECKPOINTS / "targets_dali.pt")
    ap.add_argument("--frames", default="0:600")
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encode", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--log", type=Path, default=CHECKPOINTS / "pareto.jsonl")
    args = ap.parse_args(argv)
    run_hop(args.state, args.targets, args.frames, args.rounds, args.k,
            args.scale, args.seed, args.encode, args.score, args.log)


if __name__ == "__main__":
    main()
