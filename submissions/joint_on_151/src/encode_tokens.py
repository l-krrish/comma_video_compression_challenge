#!/usr/bin/env python3
"""Re-encode a uint8 token map with the #151 probability path into a new archive.zip.

Splices the new RC64 stream into the stored BLK2 payload (models + residual unchanged)
and reattaches the warp/ext trailer.

Usage:
  python -m submissions.joint_on_151.src.encode_tokens \
      --state checkpoints/state_pr151 --tokens checkpoints/.../tokens.u8 \
      --out checkpoints/.../archive_blk2.zip
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from .entropy.rc64 import NativeEncoder
from .native_libs import ensure_libs
from .paths import CHECKPOINTS, EVAL_H, EVAL_W, N_PAIRS, NUM_CLASSES, PR151
from .pr151_env import install_shims, materialize_hpac, setup_pr151
from .token_cost import load_state


def encode(state: dict, tokens: np.ndarray, encoder_lib: Path, frames: int = N_PAIRS) -> bytes:
    setup_pr151()
    install_shims()
    from container.context_warp import apply_warp
    from runtime.residual_archive import (
        _boundary_buckets, _probability_table, _rr8_select_corrector, _sparse_class,
    )
    from runtime.ihs2 import materialize_ihs1
    from runtime.f26_inflate import _load_renderer
    from runtime.hpac_inference import optimize_sparse_evaluator
    from decoder import extfmt
    from container import hpac2 as hpac2_module
    import importlib

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    renderer_dir = PR151 / "external" / "pr141" / "cpr1"
    renderer = _load_renderer(renderer_dir)
    base_hpac = materialize_hpac(state["hpac_blob"], renderer)
    model = renderer.load_hpac(base_hpac, device)

    ext_payload = state.get("ext_payload") or b""
    prev2_record = extfmt.parse_payload(ext_payload).get("prev2") if ext_payload else None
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

    enc = NativeEncoder(encoder_lib)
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
                from runtime.residual_archive import _probability_table
                prob = _probability_table(corrected, renderer.HPAC_LOGIT_PRECISION)
                st = corrector.group_state(prob, predicted, fpos)
                row = corrector.coding_row(st)
                sym = flat[fpos].astype(np.int64)
                enc.encode(sym, row)
                corrector.observe(st, sym)
                current.reshape(-1)[dpos] = torch.from_numpy(sym).to(device)
            corrector.end_frame(current[0].to("cpu", torch.uint8).numpy().reshape(-1))
            previous2 = previous
            previous = current
            if (f + 1) % 25 == 0 or f + 1 == frames:
                print(f"encoded {f+1}/{frames}  {time.time()-t0:.0f}s", flush=True)
    stream = enc.finish()
    enc.close()
    return stream


def splice_archive(state: dict, stream: bytes) -> bytes:
    """Build a new zip archive.zip (member p) with the updated token stream."""
    setup_pr151()
    from container.payload_format import build_inner_payload, split_inner_payload

    if "compressed_models" in state and "compact_residual" in state:
        compressed_models = state["compressed_models"]
        compact_residual = state["compact_residual"]
    else:
        core, _warp = split_inner_payload(state["payload"])
        assert core.endswith(state["token_stream"])
        head = core[: len(core) - len(state["token_stream"])]
        # residual_payload = FIXED_MAGIC + compact; compact is recovered at extract.
        raise RuntimeError("state missing compressed_models/compact_residual; re-run extract_state")

    new_p = build_inner_payload(
        compressed_models, compact_residual, stream, state["warp_blob"],
    )
    buf = io.BytesIO()
    info = zipfile.ZipInfo("p", date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_STORED
    info.create_system = 3
    info.external_attr = 27525120  # PR141
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(info, new_p)
    return buf.getvalue()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", type=Path, default=CHECKPOINTS / "state_pr151")
    ap.add_argument("--tokens", type=Path, default=None)
    ap.add_argument("--frames", type=int, default=N_PAIRS)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--gate-identity", action="store_true",
                    help="encode the extracted tokens and check stream matches stored")
    args = ap.parse_args(argv)

    libs = ensure_libs()
    state = load_state(args.state)
    tokens = state["tokens"]
    if args.tokens is not None:
        tokens = np.fromfile(args.tokens, dtype=np.uint8).reshape(N_PAIRS, EVAL_H, EVAL_W)

    stream = encode(state, tokens, libs["encoder"], frames=args.frames)
    report = {
        "stream_bytes": len(stream),
        "stored_stream_bytes": len(state["token_stream"]),
        "stream_sha256": hashlib.sha256(stream).hexdigest(),
        "identical_to_stored": stream == state["token_stream"] if args.frames == N_PAIRS else None,
    }
    print(json.dumps(report, indent=2))

    if args.frames == N_PAIRS:
        archive_bytes = splice_archive(state, stream)
        out = args.out or (args.state / "archive_blk2.zip")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(archive_bytes)
        report["archive_bytes"] = len(archive_bytes)
        report["archive_sha256"] = hashlib.sha256(archive_bytes).hexdigest()
        report["out"] = str(out)
        print(json.dumps(report, indent=2))
        if args.gate_identity and stream != state["token_stream"]:
            # Find first differing byte for debugging.
            a = np.frombuffer(stream, np.uint8)
            b = np.frombuffer(state["token_stream"], np.uint8)
            lim = min(a.size, b.size)
            diff = np.flatnonzero(a[:lim] != b[:lim])
            first = int(diff[0]) if diff.size else lim
            print(f"GATE FAIL: streams differ at byte {first} (new {len(stream)} vs old {len(state['token_stream'])})",
                  file=sys.stderr)
            raise SystemExit(1)


if __name__ == "__main__":
    main()
