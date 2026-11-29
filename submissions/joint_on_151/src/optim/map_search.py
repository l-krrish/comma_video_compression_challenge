#!/usr/bin/env python3
"""Byte-priced single-pixel token search on the #151 state (one cycle's search stage).

Requires a costs dump from token_cost --dump-costs covering the frame range.

Usage:
  python -m submissions.joint_on_151.src.optim.map_search \
      --state checkpoints/run --targets checkpoints/targets_dali.pt \
      --costs checkpoints/run/costs_0_600.npy --frames 0:600
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..paths import (
    CAMERA_H, CAMERA_W, CHECKPOINTS, EVAL_H, EVAL_W, N_PAIRS, NUM_CLASSES, ORIG_BYTES, PR151, ROOT,
)
from ..native_libs import ensure_libs
from ..pr151_env import install_shims, setup_pr151
from ..token_cost import load_state


CELL = 100.0 / N_PAIRS / (EVAL_H * EVAL_W)  # score per wrong seg cell in one pair
BIT = 25.0 / ORIG_BYTES / 8.0               # score per bit


def search(state, targets, costs, frame_a: int, frame_b: int, rounds: int, k: int, out_dir: Path):
    ensure_libs()
    setup_pr151()
    install_shims()
    import sys
    sys.path.insert(0, str(ROOT))
    from modules import DistortionNet
    from runtime.f26_inflate import _load_renderer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    renderer = _load_renderer(PR151 / "external" / "pr141" / "cpr1")
    rend = renderer.SemanticTokenRenderer(96)
    rend.load_state_dict(state["renderer"], strict=True)
    rend = rend.to(device).eval()
    net = DistortionNet().eval().to(device)
    net.load_state_dicts(ROOT / "models/posenet.safetensors", ROOT / "models/segnet.safetensors", device)
    for p in list(rend.parameters()) + list(net.parameters()):
        p.requires_grad_(False)

    seg_t = targets["seg"][frame_a:frame_b].to(device).long()
    costs_t = torch.from_numpy(costs.astype(np.float32)).to(device)
    full = state["tokens"].copy()
    log = []
    t0 = time.time()

    def render_oh(onehot, pair_idx):
        v = torch.einsum("bchw,cd->bdhw", onehot, rend.token_embed.weight)
        v = rend.coord_mix(torch.cat([v, rend.coordinates(v.shape[0], device, v.dtype)], 1))
        fr = rend.frame_embed(torch.full((v.shape[0],), pair_idx, device=device))
        for blk in rend.blocks:
            v = blk(v, fr)
        x = torch.sigmoid(rend.head(F.gelu(v))) * 255.0
        x = F.interpolate(x, size=(CAMERA_H, CAMERA_W), mode="bilinear", align_corners=False).clamp(0, 255)
        return x + (x.round() - x).detach()

    def seg_logits(frame1):
        return net.segnet(net.segnet.preprocess_input(frame1[:, None]))

    for i in range(frame_b - frame_a):
        pair = frame_a + i
        cur = torch.from_numpy(full[pair]).to(device).long()
        tgt = seg_t[i]
        accepted = 0
        start_wrong = None
        bits_spent = 0.0
        for r in range(rounds):
            oh = F.one_hot(cur, NUM_CLASSES).permute(2, 0, 1)[None].float().requires_grad_(True)
            lg = seg_logits(render_oh(oh, pair))
            true = lg.gather(1, tgt[None, None])[:, 0]
            other = lg.scatter(1, tgt[None, None], -1e9).amax(1)
            margin = true - other
            wrong = margin[0] <= 0
            nwrong = int(wrong.sum())
            if start_wrong is None:
                start_wrong = nwrong
            if nwrong == 0:
                break
            torch.sigmoid(-margin / 0.05).sum().backward()
            g = oh.grad[0]
            near = F.max_pool2d(wrong.float()[None, None], 3, 1, 1)[0, 0] > 0
            gain = g - g.gather(0, cur[None])
            dbits = costs_t[i] - costs_t[i].gather(0, cur[None])
            score = gain * CELL + dbits * BIT
            score = score.masked_fill(~near[None], 1e9)
            score = score.masked_fill(F.one_hot(cur, NUM_CLASSES).permute(2, 0, 1).bool(), 1e9)
            flat = score.reshape(NUM_CLASSES, -1)
            vals, idxs = flat.view(-1).topk(k * 4, largest=False)
            cands = []
            used = set()
            for v, idx in zip(vals.tolist(), idxs.tolist()):
                cls = idx // (EVAL_H * EVAL_W)
                pix = idx % (EVAL_H * EVAL_W)
                y, x = divmod(pix, EVAL_W)
                if (y, x) in used:
                    continue
                used.add((y, x))
                cands.append((v, cls, y, x))
                if len(cands) >= k:
                    break
            if not cands:
                break
            # Exact test: apply each candidate, keep best that improves score proxy.
            best = None
            base_wrong = nwrong
            for pred_score, cls, y, x in cands:
                trial = cur.clone()
                trial[y, x] = cls
                with torch.no_grad():
                    oh_t = F.one_hot(trial, NUM_CLASSES).permute(2, 0, 1)[None].float()
                    lg_t = seg_logits(render_oh(oh_t, pair))
                    wrong_t = (lg_t.argmax(1)[0] != tgt).sum().item()
                dseg = (wrong_t - base_wrong) * CELL
                dbit = float(dbits[cls, y, x]) * BIT
                dscore = dseg + dbit
                if dscore < -1e-12 and (best is None or dscore < best[0]):
                    best = (dscore, cls, y, x, wrong_t, float(dbits[cls, y, x]))
            if best is None:
                break
            _, cls, y, x, _, db = best
            cur[y, x] = cls
            accepted += 1
            bits_spent += db
        full[pair] = cur.cpu().numpy().astype(np.uint8)
        entry = {"pair": pair, "accepted": accepted, "start_wrong": start_wrong,
                 "end_wrong": int((seg_logits(render_oh(
                     F.one_hot(cur, NUM_CLASSES).permute(2, 0, 1)[None].float(), pair)
                 ).argmax(1)[0] != tgt).sum()) if accepted else start_wrong,
                 "bits_spent": bits_spent}
        log.append(entry)
        if (i + 1) % 20 == 0 or i + 1 == frame_b - frame_a:
            print(f"search {i+1}/{frame_b-frame_a}  accepted_last={accepted}  {time.time()-t0:.0f}s", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    full.tofile(out_dir / "tokens.u8")
    # Update state tokens on disk
    state_tokens = full
    meta = {"frames": f"{frame_a}:{frame_b}", "rounds": rounds, "k": k, "log": log,
            "total_accepted": sum(e["accepted"] for e in log), "seconds": time.time() - t0}
    (out_dir / "map_search.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("total_accepted", "seconds", "frames")}, indent=2))
    return state_tokens, meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--state", type=Path, default=CHECKPOINTS / "state_pr151")
    ap.add_argument("--targets", type=Path, default=CHECKPOINTS / "targets_dali.pt")
    ap.add_argument("--costs", type=Path, required=True)
    ap.add_argument("--frames", default="0:600")
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    state = load_state(args.state)
    targets = torch.load(args.targets, weights_only=False, map_location="cpu")
    costs = np.load(args.costs)
    a, b = map(int, args.frames.split(":"))
    assert costs.shape[0] == b - a
    out = args.out or args.state
    tokens, meta = search(state, targets, costs, a, b, args.rounds, args.k, out)
    # Persist tokens into state dir
    st = {k: v for k, v in state.items() if k != "tokens"}
    torch.save(st, out / "state.pt")
    tokens.tofile(out / "tokens.u8")


if __name__ == "__main__":
    main()
