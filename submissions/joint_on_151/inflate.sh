#!/usr/bin/env bash
# Inflate joint_on_151 archive.zip -> <output_dir>/<stem>.raw
# Builds native RC64 + F26 corrector from vendor/pr151 (same flags as #151).
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <archive_dir> <output_dir> <video_names_file>" >&2
  exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCHIVE_DIR="$(cd "$1" && pwd)"
mkdir -p "$2"
OUTPUT_DIR="$(cd "$2" && pwd)"
VIDEO_NAMES_FILE="$(cd "$(dirname "$3")" && pwd)/$(basename "$3")"
PR141="$HERE/vendor/pr151/external/pr141"
BUILD_DIR="$(mktemp -d)"
trap 'rm -rf "$BUILD_DIR"' EXIT

CC_REQUESTED="${CC:-cc}"
CCBIN="$(command -v "$CC_REQUESTED" || true)"
if [ -z "$CCBIN" ]; then
  echo "a C compiler is required ('$CC_REQUESTED' unavailable; set CC)" >&2
  exit 69
fi

if [ -n "${CPR1_RC64_LIBRARY:-}" ]; then
  [ -f "$CPR1_RC64_LIBRARY" ] || { echo "missing CPR1_RC64_LIBRARY" >&2; exit 69; }
else
  "$CCBIN" -O3 -std=c11 -shared -fPIC "$PR141/runtime/entropy/rc64_backend.c" -o "$BUILD_DIR/rc64_backend.so"
  export CPR1_RC64_LIBRARY="$BUILD_DIR/rc64_backend.so"
fi

if [ -n "${F26_CORRECTOR_NATIVE_LIBRARY:-}" ]; then
  [ -f "$F26_CORRECTOR_NATIVE_LIBRARY" ] || { echo "missing F26 corrector library" >&2; exit 69; }
else
  "$CCBIN" -O3 -std=c11 -shared -fPIC -ffp-contract=off -fno-fast-math \
    "$PR141/runtime/f26_corrector_native.c" -lm -o "$BUILD_DIR/f26_corrector_native.so" \
    || { echo "f26 corrector native build failed (required)" >&2; exit 69; }
  export F26_CORRECTOR_NATIVE_LIBRARY="$BUILD_DIR/f26_corrector_native.so"
fi

cd "$HERE/vendor/pr151"
# inflate.py lives at submission root but imports vendor code; run from HERE
cd "$HERE"
"${PYTHON:-python3}" "$HERE/inflate.py" "$ARCHIVE_DIR" "$OUTPUT_DIR" "$VIDEO_NAMES_FILE"
