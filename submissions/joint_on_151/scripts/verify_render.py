#!/usr/bin/env python3
"""Check targets and render.py against the official #151 inflate output.

1. Official #151 raw scored against the cached targets -> should be ~0.1256 (targets OK).
2. render.py on a pristine #151 state -> should differ from the official raw in 0 pixels.

  python submissions/joint_on_151/scripts/verify_render.py \
      --state submissions/joint_on_151/checkpoints/pristine \
      --targets submissions/joint_on_151/checkpoints/targets_dali.pt \
      --official /tmp/pr151.raw --bytes 164361
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from submissions.joint_on_151.src.render import render_frames
from submissions.joint_on_151.src.score_fast import load_raw, score_tensors
from submissions.joint_on_151.src.token_cost import load_state


def _brief(r: dict) -> dict:
    return {k: round(v, 8) for k, v in r.items() if k in ("pose", "seg", "score")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--official", type=Path, required=True, help="raw output of the official #151 inflate")
    ap.add_argument("--bytes", type=int, default=164361)
    args = ap.parse_args()

    dev = torch.device("cuda")
    targets = torch.load(args.targets, weights_only=False, map_location="cpu")

    official = load_raw(args.official)
    print("OFFICIAL #151 vs targets       :", json.dumps(_brief(score_tensors(official, targets, args.bytes, dev))),
          " (expect ~0.1256)", flush=True)

    mine = render_frames(load_state(args.state))
    print("render.py (pristine) vs targets:", json.dumps(_brief(score_tensors(mine, targets, args.bytes, dev))), flush=True)

    for f in (0, 1):
        d = (mine[:, f] != official[:, f]).any(-1).flatten(1).sum(1)
        print(f"pairs with frame{f} diffs: {int((d > 0).sum())}  max px: {int(d.max())}  "
              f"first: {torch.nonzero(d)[:10].flatten().tolist()}", flush=True)


if __name__ == "__main__":
    main()
