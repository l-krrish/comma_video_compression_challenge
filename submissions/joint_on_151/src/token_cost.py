#!/usr/bin/env python3
"""Exact (and differentiable-proxy) token coding cost under the #151 HPAC+corrector path.

Teacher-forces a uint8 [600,384,512] map through the same probability path as
``container.token_decode.decode_tokens`` and sums -log2 p[symbol].

Usage:
  python -m submissions.joint_on_151.src.token_cost \
      --state checkpoints/state_pr151 --tokens checkpoints/state_pr151/tokens.u8
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .native_libs import ensure_libs
from .paths import CHECKPOINTS, EVAL_H, EVAL_W, N_PAIRS, NUM_CLASSES, PR151
from .pr151_env import install_shims, materialize_hpac, setup_pr151


def load_state(state_dir: Path) -> dict:
    state = torch.load(state_dir / "state.pt", weights_only=False, map_location="cpu")
    tokens_path = state_dir / "tokens.u8"
    if tokens_path.exists():
        state["tokens"] = np.fromfile(tokens_path, dtype=np.uint8).reshape(N_PAIRS, EVAL_H, EVAL_W)
    return state


def _probability_loop(state: dict, tokens: np.ndarray, device: torch.device, frames: int,
                      dump_range: tuple[int, int] | None = None):
    setup_pr151()
    install_shims()
    from container.context_warp import apply_warp
    from runtime.residual_archive import (
        _boundary_buckets, _probability_table, _rr8_select_corrector, _sparse_class, NUM_CLASSES as NC,
    )
    from runtime.ihs2 import materialize_ihs1
    from runtime.f26_inflate import _load_renderer
    from runtime.hpac_inference import optimize_sparse_evaluator
    from decoder import extfmt
    from container import hpac2 as hpac2_module
    import importlib

    assert NC == NUM_CLASSES
    renderer_dir = PR151 / "external" / "pr141" / "cpr1"
    renderer = _load_renderer(renderer_dir)
    base_hpac = materialize_hpac(state["hpac_blob"], renderer)
    model = renderer.load_hpac(base_hpac, device)

    # Optional t-2 branch from EXT record (same as token_decode).
    ext_payload = state.get("ext_payload") or b""
    prev2_record = None
    if ext_payload:
        prev2_record = extfmt.parse_payload(ext_payload).get("prev2")
    if prev2_record is not None:
        hpac_integer = importlib.import_module("hpac_integer")
        kwargs = dict(
            num_pairs=renderer.N, num_classes=renderer.NUM_CLASSES, patch=renderer.HPAC_PATCH,
            delta=renderer.HPAC_DELTA, channels=renderer.HPAC_CHANNELS, frame_dim=renderer.HPAC_FILM_DIM,
            norm_mode="none", activation="relu", use_frame_scale=True, weight_bound=127, activation_bound=127,
            use_weight_scales=True, weight_exponent_min=-6, use_spm=True, use_norm_gates=False,
        )
        if prev2_record[0] == hpac2_module.EXT_TAG_SHARE:
            hpac2 = hpac2_module.make_hpacs_class(hpac_integer)(**kwargs)
            hpac2.load_state_dict(model.state_dict(), strict=False)
            hpac2_module.unpack_record_share(prev2_record, hpac2)
        else:
            hpac2 = hpac2_module.make_hpac2_class(hpac_integer)(k2=prev2_record[1], **kwargs)
            hpac2.load_state_dict(model.state_dict(), strict=False)
            hpac2_module.unpack_record(prev2_record, hpac2.conv_past2)
        model = hpac2.eval().to(device)

    masks = renderer.group_masks(device)
    sparse = _sparse_class(renderer_dir)(model, renderer.EVAL_H, renderer.EVAL_W)
    optimize_sparse_evaluator(sparse)
    plans = []
    for mask in masks:
        flat = np.flatnonzero(mask.detach().cpu().numpy().reshape(-1))
        plans.append((torch.from_numpy(flat).to(device), flat))
    corrector = _rr8_select_corrector(renderer.EVAL_H * renderer.EVAL_W)
    table = state["table_values"]
    warp_ids = state["warp_ids"]

    LN2 = math.log(2.0)
    bits = np.zeros(frames, dtype=np.float64)
    dump = None
    if dump_range is not None:
        a, b = dump_range
        dump = np.zeros((b - a, NUM_CLASSES, EVAL_H * EVAL_W), dtype=np.float16)

    previous = torch.zeros((1, EVAL_H, EVAL_W), dtype=torch.long, device=device)
    previous2 = previous
    t0 = time.time()
    with torch.inference_mode():
        for f in range(frames):
            index = torch.tensor([f], dtype=torch.long, device=device)
            current = torch.zeros_like(previous)
            warp_id = warp_ids[f]
            if f:
                boundary = _boundary_buckets(previous[0].to("cpu", torch.uint8).numpy()).reshape(-1)
            else:
                boundary = np.full(EVAL_H * EVAL_W, 4, dtype=np.uint8)
            warped_previous = apply_warp(previous, warp_id)
            if prev2_record is not None:
                context = model.prepare_frame_context(index, warped_previous, apply_warp(previous2, warp_id))
            else:
                context = model.prepare_frame_context(index, warped_previous)
            corrector.begin_frame(boundary)
            flat = tokens[f].reshape(-1)
            for g, (dpos, fpos) in enumerate(plans):
                base = sparse.selected_logits(current, context, g).cpu().numpy()
                predicted = base.argmax(axis=1).astype(np.int64)
                feature = boundary[fpos].astype(np.int64) * NUM_CLASSES + predicted
                corrected = base + table[feature]
                prob = _probability_table(corrected, renderer.HPAC_LOGIT_PRECISION)
                state_c = corrector.group_state(prob, predicted, fpos)
                row = corrector.coding_row(state_c)
                sym = flat[fpos].astype(np.int64)
                if dump is not None and dump_range[0] <= f < dump_range[1]:
                    dump[f - dump_range[0]][:, fpos] = (-np.log(np.maximum(row, 1e-12)) / LN2).T.astype(np.float16)
                bits[f] -= np.log(np.maximum(row[np.arange(sym.size), sym], 1e-12)).sum() / LN2
                corrector.observe(state_c, sym)
                current.reshape(-1)[dpos] = torch.from_numpy(sym).to(device)
            corrector.end_frame(current[0].to("cpu", torch.uint8).numpy().reshape(-1))
            previous2 = previous
            previous = current
            if (f + 1) % 50 == 0 or f + 1 == frames:
                print(f"costed {f+1}/{frames}  {time.time()-t0:.0f}s", flush=True)
    return bits, dump


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", type=Path, default=CHECKPOINTS / "state_pr151")
    ap.add_argument("--tokens", type=Path, default=None)
    ap.add_argument("--frames", type=int, default=N_PAIRS)
    ap.add_argument("--dump-costs", default="", help="a:b range -> costs_a_b.npy float16 [n,5,H,W]")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    ensure_libs()
    state = load_state(args.state)
    tokens = state["tokens"]
    if args.tokens is not None:
        tokens = np.fromfile(args.tokens, dtype=np.uint8).reshape(N_PAIRS, EVAL_H, EVAL_W)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dump_range = None
    if args.dump_costs:
        dump_range = tuple(map(int, args.dump_costs.split(":")))

    bits, dump = _probability_loop(state, tokens, device, args.frames, dump_range)
    total_bits = float(bits.sum())
    # Non-stream archive bytes are fixed for map-only edits.
    other = len(state["payload"]) - len(state["token_stream"])
    est_stream = int(math.ceil(total_bits / 8.0))
    est_archive = other + est_stream + 30  # zip overhead ~30 for stored 'p'
    report = {
        "frames": args.frames,
        "total_bits": total_bits,
        "bits_per_frame_mean": float(bits.mean()),
        "est_stream_bytes": est_stream,
        "stored_stream_bytes": len(state["token_stream"]),
        "other_payload_bytes": other,
        "est_archive_bytes": est_archive,
    }
    print(json.dumps(report, indent=2))
    out = args.out or args.state
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "frame_bits.npy", bits)
    (out / "token_cost.json").write_text(json.dumps(report, indent=2) + "\n")
    if dump is not None:
        a, b = dump_range
        path = out / f"costs_{a}_{b}.npy"
        np.save(path, dump.reshape(b - a, NUM_CLASSES, EVAL_H, EVAL_W))
        print("wrote", path)


if __name__ == "__main__":
    main()
