#!/bin/bash
# End-to-end inflate check: our inflate.sh on the packed #153 archive must decode to exactly the same
# video as #151's own inflate.sh on the #151 archive (#153 is a lossless repack of #151).
#   cd ~/comma_video_compression_challenge && sbatch submissions/joint_on_151/slurm/test_inflate.sbatch [archive.zip]
# With an argument, also inflates that archive with our inflate.sh and reports its sha256 and timing.
#SBATCH -J j151-inflate
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o slurm-%x-%j.out
set -euo pipefail

cd "$HOME/comma_video_compression_challenge"
source .venv/bin/activate

S=submissions/joint_on_151
W=/tmp/$USER-inf-$SLURM_JOB_ID
trap 'rm -rf "$W"' EXIT
mkdir -p "$W/a" "$W/b"
cp "$S/artifacts/archive_pr153.zip" "$W/a/archive.zip"
cp "$S/artifacts/archive_pr151.zip" "$W/b/archive.zip"

echo "=== ours (inflate.sh) on #153 archive ==="
time bash "$S/inflate.sh" "$W/a" "$W/oa" public_test_video_names.txt
echo "=== official #151 inflate.sh on #151 archive ==="
time bash "$S/vendor/pr151/inflate.sh" "$W/b" "$W/ob" public_test_video_names.txt

sha256sum "$W/oa/0.raw" "$W/ob/0.raw"
if cmp -s "$W/oa/0.raw" "$W/ob/0.raw"; then echo "RESULT: IDENTICAL"; else echo "RESULT: DIFFERENT"; fi

if [ "$#" -ge 1 ]; then
  mkdir -p "$W/c" && cp "$1" "$W/c/archive.zip"
  echo "=== ours (inflate.sh) on $1 ==="
  time bash "$S/inflate.sh" "$W/c" "$W/oc" public_test_video_names.txt
  sha256sum "$W/oc/0.raw"
fi
