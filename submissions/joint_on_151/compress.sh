#!/usr/bin/env bash
# Rebuild archive.zip from the current checkpoints/run state:
#   encode tokens -> BLK2 archive -> #153 lossless pack -> submissions/joint_on_151/archive.zip
#
# Requires a prior extract + optimization run (see notebooks/colab_t4.ipynb).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
STATE="${STATE_DIR:-$HERE/checkpoints/run}"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
"$PYTHON" -m submissions.joint_on_151.src.encode_tokens --state "$STATE" --out "$STATE/archive_blk2.zip"
"$PYTHON" -m submissions.joint_on_151.src.pack_lossless --input "$STATE/archive_blk2.zip" --out "$HERE/archive.zip"
echo "Wrote $HERE/archive.zip ($(stat -c%s "$HERE/archive.zip" 2>/dev/null || stat -f%z "$HERE/archive.zip") bytes)"
