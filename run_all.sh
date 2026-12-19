#!/bin/bash
# Reproduce the final submission end to end on one CUDA GPU (SageMaker ml.g6.2xlarge, L4 24 GB).
# Every stage is seeded (random, numpy, torch, cuda). Total time is about 25 hours.
#
#   ./run_all.sh                      # writes outputs/2025320513_final.csv
#   WORK=/tmp/work ./run_all.sh       # keep intermediate files elsewhere
#   START=5 ./run_all.sh              # resume from stage 5 (earlier outputs must exist in WORK)
#
# Pretrained models: intfloat/e5-base and intfloat/e5-large (E5 v1, arXiv:2212.03533), pinned
# revisions. Their training data (CCPairs; MS-MARCO, NQ, NLI) is documented and has no Amazon data.
# Stage 7 also uses naver/splade-cocondenser-ensembledistil (MS MARCO passage ranking; pinned in
# local_splade.py) without fine-tuning, as three ranking features.
# Only the course data in data/ is used. Test reviews are used without labels: as queries,
# for joint (column) normalisation, and for confident self-training pseudo-labels.
set -euo pipefail
cd "$(dirname "$0")"

WORK=${WORK:-/home/ec2-user/SageMaker/work_v1}
OUT=${OUT:-outputs/2025320513_final.csv}
START=${START:-1}
LARGE="--base-model intfloat/e5-large --base-revision 4dc6d853a804b9c8886ede6dda8a073b7dc08a81"
P="python src/pipeline.py --work-dir $WORK"
T="python src/tune_meta.py"
META="--gammas 4 4 4 0 0"           # metadata twin: review-year, helpful-vote, verified-share gaps
mkdir -p outputs logs "$WORK/val" "$WORK/full"
stage() { [ "$1" -ge "$START" ]; }

# 1. First encoder (E5-base): in-batch symmetric InfoNCE on 16,000 training sets (4,000 held out);
#    its retrieval gives hard negatives.
if stage 1; then
$P encoder  --split val --name r1                        > logs/r1_encoder.log 2>&1
$P retrieve --split val --name r1                        > logs/r1_retrieve.log 2>&1
$P mine     --split val --name r1                        > logs/r1_mine.log 2>&1
python src/make_full_neg.py --ret "$WORK/val/r1_ret.npz" --mined "$WORK/val/r1_neg.json" \
            --out "$WORK/full/r1all_neg.json"            > logs/r1_fullneg.log 2>&1
fi

# 2. E5-base with hard negatives + review-set pair loss; confident predictions on unlabeled
#    (held-out + test) review sets become pseudo-labels (self-training).
if stage 2; then
$P encoder  --split val --name r3 --pair-weight 0.5 --negatives "$WORK/val/r1_neg.json" > logs/r3_encoder.log 2>&1
$P retrieve --split val --name r3                        > logs/r3_retrieve.log 2>&1
$P final    --split val --name r3 --rerank-k 100 --col-temperatures 0.05 --col-weights 1 > logs/r3_final.log 2>&1
$P pseudo   --split val --name r3 --rerank-k 100 --col-temperatures 0.05 --col-weights 1 --pseudo-threshold 0.8 > logs/r3_pseudo.log 2>&1
fi

# 3. Cross-encoder (E5-base, listwise learning-to-rank over 1 positive + 7 mined negatives).
if stage 3; then
$P mine     --split val --name r3                        > logs/r3_mine.log 2>&1
$P cross    --split val --name r3                        > logs/r3_cross.log 2>&1
fi

# 4. E5-large dual encoder A: 16,000 labeled sets + pseudo-labels (4,000 held out for tuning).
if stage 4; then
$P encoder  --split val --name r5 $LARGE --pair-weight 0.5 --negatives "$WORK/val/r1_neg.json" \
            --pseudo "$WORK/val/r3_pseudo.json"          > logs/r5_encoder.log 2>&1
$P twin     --split val --name r5 --twin-dump "$WORK/val/r5_twdump_val.npz" > logs/r5_dump_val.log 2>&1
$P twin     --split val --name r5 --twin-test --twin-dump "$WORK/full/r5_twdump_test.npz" > logs/r5_dump_test.log 2>&1
$T val --dump "$WORK/val/r5_twdump_val.npz" $META        > logs/r5_meta_val.log 2>&1
fi

# 5. E5-large dual encoder B: all 20,000 labeled sets + pseudo-labels.
if stage 5; then
$P encoder  --split full --name r7 $LARGE --pair-weight 0.5 --negatives "$WORK/full/r1all_neg.json" \
            --pseudo "$WORK/val/r3_pseudo.json"          > logs/r7_encoder.log 2>&1
$P twin     --split full --name r7 --twin-dump "$WORK/full/r7_twdump_test.npz" > logs/r7_dump_test.log 2>&1
fi

# 6. Final ranking: product similarity + metadata-aware twin evidence (similar labeled review sets),
#    blend of encoders A and B, column (dual-softmax) normalisation over all test queries,
#    cross-encoder rerank of the top 30.
if stage 6; then
$T test --dump "$WORK/full/r5_twdump_test.npz" --dump2 "$WORK/full/r7_twdump_test.npz" --w2 0.5 $META \
        --k 30 --ret-out "$WORK/full/fin_ret.npz" --output outputs/final_noce.csv > logs/final.log 2>&1
ln -sfn "$WORK/val/r3_cross" "$WORK/full/fin_cross"
$P rerank   --split full --name fin --rerank-k 30        >> logs/final.log 2>&1
$T test --dump "$WORK/full/r5_twdump_test.npz" --dump2 "$WORK/full/r7_twdump_test.npz" --w2 0.5 $META \
        --k 30 --ce-ret "$WORK/full/fin_ret.npz" --ce "$WORK/full/fin_ce.npy" --ce-weight 1 \
        --output outputs/final_v1.csv                    >> logs/final.log 2>&1
python src/check_submission.py outputs/final_v1.csv
fi

# 7. Content ranker (LightGBM LambdaRank over the top 50, cross-fitted on the 4,000 held-out sets)
#    with two extra feature groups: zero-shot SPLADE match (gap, rank, ratio) and review time
#    (a ridge model predicts each product's mean review year from its catalog text; products with a
#    labeled review set use their observed year instead; features are the gap to the query's review
#    year). Its score is folded into both dumps (lam 0.04), then the
#    stage-6 blend and cross-encoder rerank run again on the new candidates.
if stage 7; then
mkdir -p "$WORK/splade"
for k in catalog val3 test; do
  python src/local_splade.py --fp16 --kind $k --out "$WORK/splade/$k.npz" > logs/splade_$k.log 2>&1
done
python src/content_ltr.py --val-dump "$WORK/val/r5_twdump_val.npz" --lams 0.04 --year-feature --year-actual \
       --splade-cat "$WORK/splade/catalog.npz" --splade-val "$WORK/splade/val3.npz" \
       --splade-test "$WORK/splade/test.npz" \
       --test-dumps "$WORK/full/r5_twdump_test.npz" "$WORK/full/r7_twdump_test.npz" \
       --out-test "$WORK/full/r5y_twdump_test.npz" "$WORK/full/r7y_twdump_test.npz" > logs/content_ltr.log 2>&1
$T test --dump "$WORK/full/r5y_twdump_test.npz" --dump2 "$WORK/full/r7y_twdump_test.npz" --w2 0.5 $META \
        --k 30 --ret-out "$WORK/full/finy_ret.npz" --output outputs/final_y_noce.csv > logs/final_y.log 2>&1
ln -sfn "$WORK/val/r3_cross" "$WORK/full/finy_cross"
$P rerank   --split full --name finy --rerank-k 30       >> logs/final_y.log 2>&1
$T test --dump "$WORK/full/r5y_twdump_test.npz" --dump2 "$WORK/full/r7y_twdump_test.npz" --w2 0.5 $META \
        --k 30 --ce-ret "$WORK/full/finy_ret.npz" --ce "$WORK/full/finy_ce.npy" --ce-weight 1 \
        --output outputs/final_v2.csv --pseudo-out "$WORK/full/fin_pseudo.json" \
        --pseudo-threshold 0.8                           >> logs/final_y.log 2>&1
python src/check_submission.py outputs/final_v2.csv
fi

# 8. Self-training round 2: a third E5-large encoder (r8, r7 recipe, seed 7) trained on all labeled
#    sets + the 12,871 confident stage-7 predictions (p >= 0.8); trained on a Kaggle T4 x2 with
#    fp16 autocast. Its dump gets the same content ranker, then joins the blend with weight 0.33.
#    Cross-encoder scores are reused from stage 7; the 51,700 new top-30 pairs are scored with the
#    same cross-encoder (local_ce_fill.py; run on a Kaggle T4).
if stage 8; then
$P encoder  --split full --name r8 $LARGE --pair-weight 0.5 --negatives "$WORK/full/r1all_neg.json" \
            --pseudo "$WORK/full/fin_pseudo.json" --seed 7 --amp fp16 --data-parallel > logs/r8_encoder.log 2>&1
$P twin     --split full --name r8 --twin-dump "$WORK/full/r8_twdump_test.npz" > logs/r8_dump_test.log 2>&1
python src/content_ltr.py --val-dump "$WORK/val/r5_twdump_val.npz" --lams 0.04 --year-feature --year-actual \
       --splade-cat "$WORK/splade/catalog.npz" --splade-val "$WORK/splade/val3.npz" \
       --splade-test "$WORK/splade/test.npz" \
       --test-dumps "$WORK/full/r8_twdump_test.npz" --out-test "$WORK/full/r8y_twdump_test.npz" > logs/content_ltr_r8.log 2>&1
$T test --dump "$WORK/full/r5y_twdump_test.npz" --dump2 "$WORK/full/r7y_twdump_test.npz" --w2 0.5 \
        --dump3 "$WORK/full/r8y_twdump_test.npz" --w3 0.33 $META \
        --k 30 --ret-out "$WORK/full/fin8_ret.npz" --ce-ret "$WORK/full/finy_ret.npz" \
        --ce "$WORK/full/finy_ce.npy" --ce-weight 1 --output outputs/final_r8_noce.csv > logs/final_r8.log 2>&1
python src/local_ce_fill.py --ret "$WORK/full/fin8_ret.npz" --old-ret "$WORK/full/finy_ret.npz" \
       --old-ce "$WORK/full/finy_ce.npy" --model "$WORK/val/r3_cross" --out "$WORK/full/fin8_ce.npy" \
       --batch-size 64                                   >> logs/final_r8.log 2>&1
$T test --dump "$WORK/full/r5y_twdump_test.npz" --dump2 "$WORK/full/r7y_twdump_test.npz" --w2 0.5 \
        --dump3 "$WORK/full/r8y_twdump_test.npz" --w3 0.33 $META \
        --k 30 --ce-ret "$WORK/full/fin8_ret.npz" --ce "$WORK/full/fin8_ce.npy" --ce-weight 1 \
        --output "$OUT" --pseudo-out "$WORK/full/fin8_pseudo.json" \
        --pseudo-threshold 0.8                           >> logs/final_r8.log 2>&1
python src/check_submission.py "$OUT"
fi

# 9. Self-training round 3: a fourth E5-large encoder (r9, r8 recipe, seed 13) trained on all labeled
#    sets + the 13,012 confident stage-8 predictions (p >= 0.8); trained on a Kaggle T4 x2 (6 h).
#    Its dump gets the same content ranker and joins the blend with weight 0.5 (after r8). The new
#    top-30 pairs are scored with the same cross-encoder (local_ce_fill.py).
B9="--dump $WORK/full/r5y_twdump_test.npz --dump2 $WORK/full/r7y_twdump_test.npz --w2 0.5
    --dump3 $WORK/full/r8y_twdump_test.npz --w3 0.33 --dump4 $WORK/full/r9y_twdump_test.npz --w4 0.5"
if stage 9; then
$P encoder  --split full --name r9 $LARGE --pair-weight 0.5 --negatives "$WORK/full/r1all_neg.json" \
            --pseudo "$WORK/full/fin8_pseudo.json" --seed 13 --amp fp16 --data-parallel > logs/r9_encoder.log 2>&1
$P twin     --split full --name r9 --twin-dump "$WORK/full/r9_twdump_test.npz" > logs/r9_dump_test.log 2>&1
python src/content_ltr.py --val-dump "$WORK/val/r5_twdump_val.npz" --lams 0.04 --year-feature --year-actual \
       --splade-cat "$WORK/splade/catalog.npz" --splade-val "$WORK/splade/val3.npz" \
       --splade-test "$WORK/splade/test.npz" \
       --test-dumps "$WORK/full/r9_twdump_test.npz" --out-test "$WORK/full/r9y_twdump_test.npz" > logs/content_ltr_r9.log 2>&1
$T test $B9 $META --k 30 --ret-out "$WORK/full/fin9_ret.npz" --ce-ret "$WORK/full/fin8_ret.npz" \
        --ce "$WORK/full/fin8_ce.npy" --ce-weight 1 --output outputs/final_r9_noce.csv > logs/final_r9.log 2>&1
python src/local_ce_fill.py --ret "$WORK/full/fin9_ret.npz" --old-ret "$WORK/full/fin8_ret.npz" \
       --old-ce "$WORK/full/fin8_ce.npy" --model "$WORK/val/r3_cross" --out "$WORK/full/fin9_ce.npy" \
       --batch-size 64                                   >> logs/final_r9.log 2>&1
$T test $B9 $META --k 30 --ce-ret "$WORK/full/fin9_ret.npz" --ce "$WORK/full/fin9_ce.npy" --ce-weight 1 \
        --output outputs/final_r9_4way.csv --pseudo-out "$WORK/full/fin9_pseudo.json" \
        --pseudo-threshold 0.8                           >> logs/final_r9.log 2>&1
python src/check_submission.py outputs/final_r9_4way.csv
fi

# 10. Category prior correction (CPU, ~3 min). Training sets follow fixed per-category quotas
#     (350 leaves x 20, 100 x 35, 50 x 190) while the test queries are close to uniform over the 500
#     leaves (~40 each). Leaf category per catalog product (true label if labeled, else a TF-IDF
#     LinearSVC), top-1 counts per category in the stage-9 ranking, then each product gets
#     alpha * 0.02 * log((40+5)/(count+5)) added after the cross-encoder (alpha 5).
if stage 10; then
python src/category_prior.py --submission outputs/final_r9_4way.csv --out "$WORK/full/cat_bias.npy" > logs/category_prior.log 2>&1
$T test $B9 $META --k 30 --ce-ret "$WORK/full/fin9_ret.npz" --ce "$WORK/full/fin9_ce.npy" --ce-weight 1 \
        --cat-bias "$WORK/full/cat_bias.npy" --cat-alpha 5 --output "$OUT" >> logs/category_prior.log 2>&1
python src/check_submission.py "$OUT"
fi

# 11. Self-training round 4 (T4 x2, ~6.5 h): fifth E5-large encoder (r10, seed 21) on all labeled sets
#     plus the 13,187 confident stage-9 predictions. Same content ranker; five-way blend (r10 weight
#     0.2); the new top-30 pairs get cross-encoder scores; then the stage-10 category prior, recomputed
#     on the five-way ranking, with alpha 4.
if stage 11; then
$P encoder  --split full --name r10 $LARGE --pair-weight 0.5 --negatives "$WORK/full/r1all_neg.json" \
            --pseudo "$WORK/full/fin9_pseudo.json" --seed 21 --amp fp16 --data-parallel > logs/r10_encoder.log 2>&1
$P twin     --split full --name r10 --twin-dump "$WORK/full/r10_twdump_test.npz" > logs/r10_dump_test.log 2>&1
python src/content_ltr.py --val-dump "$WORK/val/r5_twdump_val.npz" --lams 0.04 --year-feature --year-actual \
       --splade-cat "$WORK/splade/catalog.npz" --splade-val "$WORK/splade/val3.npz" \
       --splade-test "$WORK/splade/test.npz" \
       --test-dumps "$WORK/full/r10_twdump_test.npz" --out-test "$WORK/full/r10y_twdump_test.npz" > logs/content_ltr_r10.log 2>&1
B10="$B9 --dump5 $WORK/full/r10y_twdump_test.npz --w5 0.2"
$T test $B10 $META --k 30 --ret-out "$WORK/full/fin10_ret.npz" --ce-ret "$WORK/full/fin9_ret.npz" \
        --ce "$WORK/full/fin9_ce.npy" --ce-weight 1 --output outputs/final_r10_noce.csv > logs/final_r10.log 2>&1
python src/local_ce_fill.py --ret "$WORK/full/fin10_ret.npz" --old-ret "$WORK/full/fin9_ret.npz" \
       --old-ce "$WORK/full/fin9_ce.npy" --model "$WORK/val/r3_cross" --out "$WORK/full/fin10_ce.npy" \
       --batch-size 64                                   >> logs/final_r10.log 2>&1
$T test $B10 $META --k 30 --ce-ret "$WORK/full/fin10_ret.npz" --ce "$WORK/full/fin10_ce.npy" --ce-weight 1 \
        --output outputs/final_r10_5way.csv              >> logs/final_r10.log 2>&1
python src/category_prior.py --submission outputs/final_r10_5way.csv --out "$WORK/full/cat_bias10.npy" >> logs/final_r10.log 2>&1
$T test $B10 $META --k 30 --ce-ret "$WORK/full/fin10_ret.npz" --ce "$WORK/full/fin10_ce.npy" --ce-weight 1 \
        --cat-bias "$WORK/full/cat_bias10.npy" --cat-alpha 4 --output "$OUT" >> logs/final_r10.log 2>&1
python src/check_submission.py "$OUT"
fi
