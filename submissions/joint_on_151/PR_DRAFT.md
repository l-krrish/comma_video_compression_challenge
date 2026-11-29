# submission name:

joint_on_151

# upload zipped `archive.zip`

_TODO: attach archive.zip after Colab optimization beats 0.12478_

# report.txt

_TODO: paste evaluate.sh report_

# does your submission require gpu for evaluation (inflation)?

yes

# did you include the compression script? and want it to be merged?

yes — `compress.sh` rebuilds from `checkpoints/run` (encode tokens + #153 lossless pack). Training/search lives under `src/optim/`.

# is this submission competitive or innovative? explain why

Competitive: joint cycle/hop rate-distortion optimization (#146 methodology) applied to the #151 semantic state with #151’s improved HPAC (t−2 + richer corrector), then #152/#153 lossless packing.

# additional comments

### Lineage

Builds on #151 `darskkaa_rdo` (decoder + starting archive), #146 `joint_hops` (cycle/hop optimization), #150 `semantic_folded`, #140/#141 container/renderer, #152/#153 lossless packing. Full credits in `NOTICE.txt`.

### Method

1. Extract editable tokens / renderer / carrier / HPAC from the public #151 archive.
2. Run joint cycles (map train/search priced with exact #151 code length → carrier GN refit → free gray/amplitude retune).
3. Run renderer hops (large renderer move → map re-search → carrier refit).
4. Re-encode the token stream with RC64; apply #153 SMP4 lossless packing.

### AI assistance

AI tools helped scaffold extract/encode/score/optim wrappers and the Colab notebook. I own the optimization runs, admission decisions, and this PR text.

### Verification

- Tesla T4, PyTorch 2.9+cu128
- Inflated raw: 3,662,409,600 bytes
- _TODO: SHA-256 of inflated raw_
