#!/bin/bash
# Reproduce the final submission end to end on one CUDA GPU (SageMaker ml.g6.2xlarge, L4 24 GB).
# Every stage is seeded (random, numpy, torch, cuda). Total time is about 6-7 hours with e5-base-v2.
#
#   ./run_all.sh                      # writes outputs/2025320513_final.csv
#   WORK=/tmp/work ./run_all.sh       # keep intermediate files elsewhere
#
# Only the course data in data/ is used. Test reviews are used without labels: as queries,
# for joint (column) normalisation, and for confident self-training pseudo-labels.
set -euo pipefail
cd "$(dirname "$0")"

WORK=${WORK:-/home/ec2-user/SageMaker/work}
OUT=${OUT:-outputs/2025320513_final.csv}
BASE=${BASE:-}   # e.g. "--base-model intfloat/e5-large-v2 --base-revision f169b11e22de13617baa190a028a32f3493550b6"
P="python pipeline.py --work-dir $WORK"
mkdir -p outputs logs "$WORK/val" "$WORK/full"

# 1. First encoder: E5 + in-batch symmetric InfoNCE, trained on 16,000 training sets (4,000 held out).
$P encoder  --split val --name r1 $BASE                  > logs/r1_encoder.log 2>&1
$P retrieve --split val --name r1                        > logs/r1_retrieve.log 2>&1
$P mine     --split val --name r1                        > logs/r1_mine.log 2>&1

# 2. Main encoder: hard negatives mined by r1 + review-set pair loss (3 vs 2 reviews of one product).
$P encoder  --split val --name r3 $BASE --pair-weight 0.5 --negatives "$WORK/val/r1_neg.json" > logs/r3_encoder.log 2>&1
$P retrieve --split val --name r3                        > logs/r3_retrieve.log 2>&1
$P final    --split val --name r3 --rerank-k 100 --col-temperatures 0.05 --col-weights 1 > logs/r3_final.log 2>&1

# 3. Self-training: confident top-1 predictions on unlabeled (held-out + test) review sets.
$P pseudo   --split val --name r3 --rerank-k 100 --col-temperatures 0.05 --col-weights 1 --pseudo-threshold 0.8 > logs/r3_pseudo.log 2>&1
$P encoder  --split val --name r4 $BASE --pair-weight 0.5 --negatives "$WORK/val/r1_neg.json" \
            --pseudo "$WORK/val/r3_pseudo.json"          > logs/r4_encoder.log 2>&1
$P retrieve --split val --name r4                        > logs/r4_retrieve.log 2>&1
$P final    --split val --name r4 --rerank-k 100 --col-temperatures 0 0.05 0.1 --col-weights 1 > logs/r4_final.log 2>&1

# 4. Twin evidence: similarity of each test review set to the 20,000 labeled training review sets.
$P twin     --split val --name r4 --twin-betas 0.2 --twin-temps 0.01 > logs/r4_twin_val.log 2>&1
$P twin     --split val --name r4 --twin-test --twin-betas 0.2 --twin-temps 0.01 > logs/r4_twin_test.log 2>&1

# 5. Cross-encoder (learning-to-rank, listwise over 1 positive + 7 mined negatives), then rerank top 30.
$P mine     --split val --name r3                        > logs/r3_mine.log 2>&1
$P cross    --split val --name r3                        > logs/r3_cross.log 2>&1
ln -sfn "$WORK/val/r3_cross" "$WORK/full/r4tw_cross"
$P rerank   --split full --name r4tw --rerank-k 30       > logs/r4tw_rerank.log 2>&1

# 6. Final ranking: row softmax + column (dual-softmax) normalisation over all test queries.
$P final    --split full --name r4tw --rerank-k 30 --col-temperatures 0.05 --col-weights 1 \
            --ce-weight 1 --output "$OUT"                > logs/final.log 2>&1
python check_submission.py "$OUT"
