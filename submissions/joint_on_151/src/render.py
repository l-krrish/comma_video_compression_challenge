#!/usr/bin/env python3
"""Render camera-res frames from extracted state (+ optional token overrides) into memory or .raw.

Usage:
  python -m submissions.joint_on_151.src.render \
      --state checkpoints/state_pr151 --out checkpoints/state_pr151/frames.pt
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .native_libs import ensure_libs
from .paths import CAMERA_H, CAMERA_W, CHECKPOINTS, EVAL_H, EVAL_W, N_PAIRS, PR151
from .pr151_env import install_shims, setup_pr151
from .token_cost import load_state


def render_frames(state: dict, tokens: np.ndarray | None = None, device: torch.device | None = None,
                  gray: float | None = None, amplitude: float | None = None) -> torch.Tensor:
    """Return uint8 tensor [600,2,H,W,3] on CPU."""
    ensure_libs()
    setup_pr151()
    install_shims()
    from runtime.f26_inflate import _load_renderer
    from runtime.frame0_selector import SelectorMode, apply_pixel_mode

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    renderer = _load_renderer(PR151 / "external" / "pr141" / "cpr1")
    tokens_t = torch.from_numpy(
        tokens if tokens is not None else state["tokens"]
    ).to(device)
    assert tuple(tokens_t.shape) == (N_PAIRS, EVAL_H, EVAL_W)

    semantic = renderer.SemanticTokenRenderer(96)
    semantic.load_state_dict(state["renderer"], strict=True)
    semantic = semantic.eval().to(device)

    basis = state["basis"].to(device)
    coefficients = state["coefficients"].to(device)
    gray_v = float(state["gray"] if gray is None else gray)
    amp_v = float(state["amplitude"] if amplitude is None else amplitude)
    # Match inflate_core.render_video37 numerics.
    basis_n = renderer.normalized_basis(basis)

    # EXT records from the archive trailer, applied exactly as decoder.inflate_core.render_video37 does.
    # EXT1 = per-pair grid residual added to the carrier base (frame 0 / PoseNet).
    # EXT2 = master-frame correction; #151's inflate has no decoder for it, so refuse rather than diverge.
    from decoder import extfmt
    from decoder.inflate_core import grid_residual
    ext_payload = state.get("ext_payload") or b""
    exts = extfmt.parse_payload(ext_payload) if ext_payload else {"ext1": None, "ext2": None}
    if exts.get("ext2") is not None:
        raise NotImplementedError("archive has an EXT2 record; render.py cannot reproduce it")
    resid = {}
    if exts.get("ext1") is not None:
        e1 = exts["ext1"]
        for pid, q in e1["q"].items():
            resid[int(pid)] = grid_residual(q, e1["step"], e1["fam"], device)

    out = torch.empty((N_PAIRS, 2, CAMERA_H, CAMERA_W, 3), dtype=torch.uint8)
    with torch.no_grad():
        for start in range(0, N_PAIRS, 8):
            end = min(start + 8, N_PAIRS)
            indices = torch.arange(start, end, device=device)
            sem = semantic(tokens_t[start:end].long(), indices)
            master = F.interpolate(sem, size=(CAMERA_H, CAMERA_W), mode="bilinear", align_corners=False)
            master = master.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu()
            out[start:end, 1] = master

        for start in range(0, N_PAIRS, 64):
            end = min(start + 64, N_PAIRS)
            carrier = torch.einsum("bk,kchw->bchw", coefficients[start:end], basis_n) / math.sqrt(renderer.CARRIER_DIM)
            base = gray_v + amp_v * carrier
            for pair in range(start, end):
                if pair in resid:
                    base[pair - start] = base[pair - start] + resid[pair][None]
            slave = F.interpolate(base.clamp(0, 255).round(), size=(CAMERA_H, CAMERA_W),
                                  mode="bicubic", align_corners=False)
            slave = slave.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu()
            out[start:end, 0] = slave

    selector = state.get("selector")
    if selector is not None:
        modes, indices = selector["modes"], selector["indices"]
        for mi, mode in enumerate(modes):
            if isinstance(mode, (tuple, list)):
                mode = SelectorMode(*mode)
            ids = np.flatnonzero(np.asarray(indices[:N_PAIRS]) == mi)
            if ids.size:
                frames = out[ids, 0].numpy().copy()
                out[ids, 0] = torch.from_numpy(apply_pixel_mode(frames, mode))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", type=Path, default=CHECKPOINTS / "state_pr151")
    ap.add_argument("--tokens", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--raw", type=Path, default=None, help="also write headerless 0.raw")
    args = ap.parse_args(argv)

    state = load_state(args.state)
    tokens = None
    if args.tokens is not None:
        tokens = np.fromfile(args.tokens, dtype=np.uint8).reshape(N_PAIRS, EVAL_H, EVAL_W)
    frames = render_frames(state, tokens)
    out = args.out or (args.state / "frames.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"frames": frames}, out)
    print(f"wrote {out} shape={tuple(frames.shape)}")
    if args.raw is not None:
        args.raw.parent.mkdir(parents=True, exist_ok=True)
        flat = frames.view(1200, CAMERA_H, CAMERA_W, 3).numpy()
        flat.tofile(args.raw)
        print(f"wrote {args.raw} bytes={args.raw.stat().st_size}")


if __name__ == "__main__":
    main()
