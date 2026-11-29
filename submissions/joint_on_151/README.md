# joint_on_151

Beat the current #1 (`hypery11_carrier_joint` / #153, score **0.12478**) by re-running
[#146-style joint cycles/hops](https://github.com/RChang06/comma_joint_hops) on the
editable **#151 semantic state** (tokens / renderer / carrier / HPAC), then re-applying
#152/#153 lossless packing.

See [NOTICE.txt](NOTICE.txt) for full lineage credit.

## Layout

| path | role |
|---|---|
| `vendor/pr151` | #151 decoder (inflate path) |
| `vendor/pr152`, `vendor/pr153` | lossless packers |
| `vendor/joint_hops_tools` | #146 research tools (reference) |
| `artifacts/` | pinned public archives + MANIFEST |
| `src/` | extract / cost / encode / score / optim / pack |
| `notebooks/colab_t4.ipynb` | Colab T4 runner (Drive checkpoints) |
| `checkpoints/` | local / Drive optimization state |

## Colab T4 (recommended)

1. Open `notebooks/colab_t4.ipynb` on a **T4** runtime (PyTorch 2.9 + cu128).
2. Mount Drive, clone this repo, sync `videos/` + `models/`.
3. Run cells in order: deps → extract #151 state → make targets → **one cycle or hop per session**.
4. After a score improvement: `compress.sh` (encode + lossless pack) → `evaluate.sh --device cuda`.

## Local CPU helpers (no GPU)

```bash
# Rebuild #153 exactly from public #151+#152 (sanity)
python3 -m submissions.joint_on_151.src.pack_lossless --from-baselines \
  --out /tmp/pr153_rebuild.zip
```

## Inflate / evaluate

```bash
bash evaluate.sh --submission-dir ./submissions/joint_on_151 --device cuda
```

`inflate.sh` accepts either a #151 BLK2 archive or a #152/#153 SMP3/SMP4 packed archive.

## Optimization loop (one session)

```bash
# after extract + targets exist under checkpoints/run and checkpoints/targets_dali.pt
python3 -m submissions.joint_on_151.src.optim.cycle \
  --state submissions/joint_on_151/checkpoints/run \
  --targets submissions/joint_on_151/checkpoints/targets_dali.pt \
  --encode --score

python3 -m submissions.joint_on_151.src.optim.hop \
  --state submissions/joint_on_151/checkpoints/run \
  --targets submissions/joint_on_151/checkpoints/targets_dali.pt \
  --encode --score

bash submissions/joint_on_151/compress.sh
```

Admission rule: keep a change only when the full score
`100·seg + √(10·pose) + 25·bytes/N` over all 600 pairs improves.
