#!/usr/bin/env python3
"""Fast in-memory score against cached DALI/CPU targets (no 3.6 GB .raw required if frames tensor given).

score = 100*seg + sqrt(10*pose) + 25*bytes/ORIG

Usage:
  # from inflated raw:
  python -m submissions.joint_on_151.src.score_fast \
      --targets checkpoints/targets_dali.pt \
      --raw submissions/joint_on_151/inflated/0.raw \
      --bytes 164361

  # from uint8 NHWC tensor .pt (shape [1200,H,W,3] or [600,2,H,W,3]):
  python -m submissions.joint_on_151.src.score_fast --targets ... --frames frames.pt --bytes ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .paths import CAMERA_H, CAMERA_W, CHECKPOINTS, ORIG_BYTES, ROOT


def score_tensors(
    frames_u8: torch.Tensor,
    targets: dict,
    archive_bytes: int,
    device: torch.device,
    batch_size: int = 16,
) -> dict:
    """frames_u8: [600,2,H,W,3] uint8 on CPU or device."""
    sys.path.insert(0, str(ROOT))
    from modules import DistortionNet

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = DistortionNet().eval().to(device)
    net.load_state_dicts(ROOT / "models/posenet.safetensors", ROOT / "models/segnet.safetensors", device)

    if frames_u8.ndim == 4:
        # [1200,H,W,3] -> [600,2,H,W,3]
        assert frames_u8.shape[0] == 1200
        frames_u8 = frames_u8.view(600, 2, *frames_u8.shape[1:])
    assert list(frames_u8.shape) == [600, 2, CAMERA_H, CAMERA_W, 3]

    gt_pose = targets["pose"].to(device).float()
    gt_seg = targets["seg"].to(device).long()
    pose_sum = seg_sum = 0.0
    pairs = 600
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, pairs, batch_size):
            batch = frames_u8[i:i + batch_size].to(device)
            pose_out, seg_out = net(batch)
            p = pose_out["pose"][..., :6] - gt_pose[i:i + batch_size, :6]
            pose_sum += p.pow(2).mean(dim=1).sum().item()
            seg_sum += (seg_out.argmax(dim=1) != gt_seg[i:i + batch_size]).float().mean(dim=(1, 2)).sum().item()
    pose = pose_sum / pairs
    seg = seg_sum / pairs
    rate = archive_bytes / ORIG_BYTES
    score = 100 * seg + math.sqrt(10 * pose) + 25 * rate
    return {
        "pairs": pairs,
        "pose": pose,
        "seg": seg,
        "bytes": archive_bytes,
        "rate": rate,
        "score": score,
        "term_seg": 100 * seg,
        "term_pose": math.sqrt(10 * pose),
        "term_rate": 25 * rate,
        "seconds": time.time() - t0,
    }


def load_raw(path: Path) -> torch.Tensor:
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    expected = 1200 * CAMERA_H * CAMERA_W * 3
    if raw.size != expected:
        raise ValueError(f"raw size {raw.size} != {expected}")
    arr = np.asarray(raw).reshape(600, 2, CAMERA_H, CAMERA_W, 3)
    return torch.from_numpy(np.ascontiguousarray(arr))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", type=Path, default=CHECKPOINTS / "targets_dali.pt")
    ap.add_argument("--raw", type=Path, default=None)
    ap.add_argument("--frames", type=Path, default=None, help=".pt uint8 frames")
    ap.add_argument("--bytes", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=int(os.environ.get("SCORE_BATCH", "16")))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    targets = torch.load(args.targets, weights_only=False, map_location="cpu")
    if args.frames is not None:
        frames = torch.load(args.frames, weights_only=False, map_location="cpu")
        if isinstance(frames, dict):
            frames = frames["frames"]
    elif args.raw is not None:
        frames = load_raw(args.raw)
    else:
        raise SystemExit("provide --raw or --frames")

    result = score_tensors(frames, targets, args.bytes, device, args.batch_size)
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
