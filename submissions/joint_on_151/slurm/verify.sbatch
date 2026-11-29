#!/bin/bash
# Verify targets + render.py against the official #151 inflate on tiramisu.
#   cd ~/comma_video_compression_challenge && sbatch submissions/joint_on_151/slurm/verify.sbatch
#SBATCH -J j151-verify
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o slurm-%x-%j.out
set -euo pipefail

cd "$HOME/comma_video_compression_challenge"
source .venv/bin/activate
export PYTHONPATH="$PWD"

S=submissions/joint_on_151
CK=$S/checkpoints
WORK=/tmp/$USER-pr151-$SLURM_JOB_ID
RAW=$WORK/out/0.raw
trap 'rm -rf "$WORK"' EXIT

nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
python -c "import sys, torch; print(sys.version.split()[0], torch.__version__)"

if [ ! -f "$CK/targets_dali.pt" ]; then
  echo "=== make targets ==="
  nice python -m submissions.joint_on_151.src.make_targets --out "$CK/targets_dali.pt"
fi

echo "=== extract pristine #151 state ==="
rm -rf "$CK/pristine"
nice python -m submissions.joint_on_151.src.checkpoint init --from "$S/artifacts/archive_pr151.zip" --out "$CK/pristine"

echo "=== official #151 inflate (its own inflate.sh) ==="
mkdir -p "$WORK/in" && cp "$S/artifacts/archive_pr151.zip" "$WORK/in/archive.zip"
nice bash "$S/vendor/pr151/inflate.sh" "$WORK/in" "$WORK/out" public_test_video_names.txt
ls -l "$RAW"

echo "=== compare ==="
nice python "$S/scripts/verify_render.py" --state "$CK/pristine" --targets "$CK/targets_dali.pt" --official "$RAW" --bytes 164361
