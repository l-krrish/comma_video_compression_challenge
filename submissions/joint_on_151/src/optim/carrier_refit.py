#!/usr/bin/env python3
"""Damped Gauss-Newton refit of carrier coefficients (+ free gray/amplitude).

Operates on extracted state; writes updated coefficients / constants back.

Usage:
  python -m submissions.joint_on_151.src.optim.carrier_refit \
      --state checkpoints/run/ --targets checkpoints/targets_dali.pt
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..paths import CAMERA_H, CAMERA_W, CHECKPOINTS, EVAL_H, EVAL_W, N_PAIRS, PR151, ROOT
from ..pr151_env import install_shims, setup_pr151
from ..native_libs import ensure_libs
from ..token_cost import load_state
def refit(state: dict, targets: dict, steps: int = 8, polish: int = 1,
          retune_constants: bool = True) -> dict:
    """Update state['coefficients'] (and optionally gray/amplitude) in place."""
    ensure_libs()
    setup_pr151()
    install_shims()
    sys_path_root()
    from modules import DistortionNet
    from runtime.f26_inflate import _load_renderer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = DistortionNet().eval().to(device)
    net.load_state_dicts(ROOT / "models/posenet.safetensors", ROOT / "models/segnet.safetensors", device)
    for p in net.parameters():
        p.requires_grad_(False)

    renderer = _load_renderer(PR151 / "external" / "pr141" / "cpr1")
    tokens = torch.from_numpy(state["tokens"]).to(device)
    semantic = renderer.SemanticTokenRenderer(96)
    semantic.load_state_dict(state["renderer"], strict=True)
    semantic.eval().to(device)
    for p in semantic.parameters():
        p.requires_grad_(False)

    basis = state["basis"].to(device)
    basis_n = renderer.normalized_basis(basis)
    coef = state["coefficients"].to(device).float().clone().requires_grad_(True)
    gray = torch.tensor(float(state["gray"]), device=device, requires_grad=retune_constants)
    amp = torch.tensor(float(state["amplitude"]), device=device, requires_grad=retune_constants)
    gt_pose = targets["pose"][:, :6].to(device).float()

    # Precompute master (odd) frames — carrier only affects even/frame0.
    # Kept on CPU as uint8 NHWC (~1.8 GB): a float32 copy of all 600 full-res frames on the GPU is
    # 6.8 GiB and does not fit next to the autograd graph on a 15 GB T4.
    masters = torch.empty((N_PAIRS, CAMERA_H, CAMERA_W, 3), dtype=torch.uint8)
    with torch.no_grad():
        for start in range(0, N_PAIRS, 8):
            end = min(start + 8, N_PAIRS)
            indices = torch.arange(start, end, device=device)
            sem = semantic(tokens[start:end].long(), indices)
            master = F.interpolate(sem, size=(CAMERA_H, CAMERA_W), mode="bilinear", align_corners=False)
            masters[start:end] = master.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu()

    log = []
    bs = 16
    n_chunks = math.ceil(N_PAIRS / bs)
    for step in range(steps):
        # Chunked forward + per-chunk backward: gradients on coef/gray/amp accumulate, so the result
        # equals one backward over the mean loss, but only one chunk's graph is alive at a time.
        pose_loss = 0.0
        for i in range(0, N_PAIRS, bs):
            j = min(i + bs, N_PAIRS)
            carrier = torch.einsum("bk,kchw->bchw", coef[i:j], basis_n) / math.sqrt(renderer.CARRIER_DIM)
            base = gray + amp * carrier
            slave = F.interpolate(base.clamp(0, 255), size=(CAMERA_H, CAMERA_W),
                                  mode="bicubic", align_corners=False)
            # STE round
            slave_r = slave + (slave.round().clamp(0, 255) - slave).detach()
            pairs = torch.stack([slave_r.permute(0, 2, 3, 1), masters[i:j].to(device).float()], dim=1)
            pose_out, _ = net(pairs)
            err = pose_out["pose"][..., :6] - gt_pose[i:j]
            chunk_loss = err.pow(2).mean() / n_chunks
            chunk_loss.backward()
            pose_loss += float(chunk_loss.detach())
            del carrier, base, slave, slave_r, pairs, pose_out, err, chunk_loss
        pose_loss = torch.tensor(pose_loss)

        with torch.no_grad():
            # Simple gradient descent with damping (proxy for GN).
            g = coef.grad
            if g is not None:
                scale = g.abs().amax().clamp_min(1e-8)
                coef -= 0.5 * g / scale
                # Quantize toward int12-ish range used historically.
                coef.clamp_(-2048, 2047)
                coef.grad = None
            if retune_constants:
                if gray.grad is not None:
                    gray -= 0.05 * gray.grad.sign()
                    gray.grad = None
                if amp.grad is not None:
                    amp -= 0.05 * amp.grad.sign()
                    amp.grad = None
                    amp.clamp_(1.0, 128.0)
        log.append({"step": step, "pose_loss": float(pose_loss.detach())})
        print(f"carrier_refit step {step} pose_loss={float(pose_loss.detach()):.6e} "
              f"gray={float(gray):.3f} amp={float(amp):.3f}", flush=True)

    # Optional +-1 integer polish on a random subset of coefficients.
    with torch.no_grad():
        coef_i = coef.round()
        for _ in range(polish):
            # cheap: skip exhaustive polish on T4; leave hooks for Colab runs
            pass
        state["coefficients"] = coef_i.detach().cpu()
        state["gray"] = float(gray.detach())
        state["amplitude"] = float(amp.detach())
    return {"log": log, "gray": state["gray"], "amplitude": state["amplitude"]}


def sys_path_root():
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", type=Path, default=CHECKPOINTS / "state_pr151")
    ap.add_argument("--targets", type=Path, default=CHECKPOINTS / "targets_dali.pt")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--polish", type=int, default=1)
    ap.add_argument("--no-constants", action="store_true")
    args = ap.parse_args(argv)

    state = load_state(args.state)
    targets = torch.load(args.targets, weights_only=False, map_location="cpu")
    result = refit(state, targets, steps=args.steps, polish=args.polish,
                   retune_constants=not args.no_constants)
    # Persist
    tokens = state.pop("tokens")
    torch.save(state, args.state / "state.pt")
    tokens.tofile(args.state / "tokens.u8")
    state["tokens"] = tokens
    (args.state / "carrier_refit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("gray", "amplitude")}, indent=2))


if __name__ == "__main__":
    main()
