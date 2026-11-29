#!/usr/bin/env python3
"""Cache SegNet argmax + PoseNet pose for the original video (DALI/CUDA path).

Usage (on T4 / CUDA machine):
  python -m submissions.joint_on_151.src.make_targets \
      --out checkpoints/targets_dali.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

from .paths import CHECKPOINTS, ROOT


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=CHECKPOINTS / "targets_dali.pt")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(args.root))
    from frame_utils import DaliVideoDataset, AVVideoDataset
    from modules import DistortionNet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    net = DistortionNet().eval().to(device)
    net.load_state_dicts(args.root / "models/posenet.safetensors",
                         args.root / "models/segnet.safetensors", device)

    Dataset = DaliVideoDataset if device.type == "cuda" else AVVideoDataset
    ds = Dataset(["0.mkv"], data_dir=args.root / "videos", batch_size=args.batch_size, device=device)
    ds.prepare_data()

    poses, segs = [], []
    t0 = time.time()
    with torch.inference_mode():
        for _, idx, batch in ds:
            pose_out, seg_out = net(batch.to(device))
            poses.append(pose_out["pose"].float().cpu())
            segs.append(seg_out.argmax(dim=1).to(torch.uint8).cpu())
            if idx % 25 == 0:
                print(f"batch {idx} pairs {sum(p.shape[0] for p in poses)} {time.time()-t0:.0f}s", flush=True)
    pose = torch.cat(poses)
    seg = torch.cat(segs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"pose": pose, "seg": seg, "device_path": device.type}, args.out)
    print(f"saved {args.out} pose={tuple(pose.shape)} seg={tuple(seg.shape)}")


if __name__ == "__main__":
    main()
