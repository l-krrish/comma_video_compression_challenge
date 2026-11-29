"""Path constants for the joint_on_151 submission tree."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
SUB = HERE.parent
ROOT = SUB.parent.parent  # challenge repo root
VENDOR = SUB / "vendor"
PR151 = VENDOR / "pr151"
PR152 = VENDOR / "pr152"
PR153 = VENDOR / "pr153"
PR146_TOOLS = VENDOR / "joint_hops_tools" / "tools"
ARTIFACTS = SUB / "artifacts"
CHECKPOINTS = SUB / "checkpoints"
BUILD = SUB / "build"

ARCHIVE_PR151 = ARTIFACTS / "archive_pr151.zip"
ARCHIVE_PR152 = ARTIFACTS / "archive_pr152.zip"
ARCHIVE_PR153 = ARTIFACTS / "archive_pr153.zip"

ORIG_BYTES = 37_545_489
N_PAIRS = 600
EVAL_H, EVAL_W = 384, 512
CAMERA_H, CAMERA_W = 874, 1164
NUM_CLASSES = 5
