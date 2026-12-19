#!/bin/bash
# Rebuilds outputs/2025320513_final.csv from the released intermediate files (no GPU, about a
# minute on CPU): the last command of run_all.sh stage 11, run on the saved five-way dumps,
# cross-encoder scores and category bias. See "Released intermediate files" in README.md.
set -euo pipefail
cd "$(dirname "$0")"
WORK=${WORK:-work}
OUT=${OUT:-outputs/2025320513_final.csv}
F="$WORK/full"
mkdir -p "$(dirname "$OUT")"
python src/tune_meta.py test \
    --dump "$F/r5y_twdump_test.npz" --dump2 "$F/r7y_twdump_test.npz" --w2 0.5 \
    --dump3 "$F/r8y_twdump_test.npz" --w3 0.33 --dump4 "$F/r9y_twdump_test.npz" --w4 0.5 \
    --dump5 "$F/r10y_twdump_test.npz" --w5 0.2 --gammas 4 4 4 0 0 \
    --k 30 --ce-ret "$F/fin10_ret.npz" --ce "$F/fin10_ce.npy" --ce-weight 1 \
    --cat-bias "$F/cat_bias10.npy" --cat-alpha 4 --output "$OUT"
python src/check_submission.py "$OUT"
