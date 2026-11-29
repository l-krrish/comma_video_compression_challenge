#!/usr/bin/env bash
# Inflate joint_on_151 archive -> <output_dir>/<stem>.raw (uint8 RGB, 1200x874x1164x3, no header).
#   1) inflate.py: unpack the #152/#153 lossless layout (SMP4) back to #151's BLK2 payload `p`.
#   2) vendor/pr151/inflate.sh: #151's own decoder. It builds the native RC64 + F26 corrector libraries
#      with its required flags and runs from its own root (its runtime resolves external/pr141 relative to it).
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <archive_dir> <output_dir> <video_names_file>" >&2
  exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCHIVE_DIR="$(cd "$1" && pwd)"
mkdir -p "$2"
OUTPUT_DIR="$(cd "$2" && pwd)"
NAMES="$(cd "$(dirname "$3")" && pwd)/$(basename "$3")"
SCRATCH="$(mktemp -d)"
trap 'rm -rf "$SCRATCH"' EXIT

"${PYTHON:-python3}" "$HERE/inflate.py" "$ARCHIVE_DIR" "$SCRATCH"
bash "$HERE/vendor/pr151/inflate.sh" "$SCRATCH" "$OUTPUT_DIR" "$NAMES"
