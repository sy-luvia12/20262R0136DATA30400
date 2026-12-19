#!/bin/bash
# Reproduces outputs/2025320513_final.csv from the course data in data/ (about 25 hours on GPU).
#
#   ./run_all.sh                   # intermediate files in work/, logs in logs/
#   WORK=/path/to/work ./run_all.sh
#   START=5 ./run_all.sh           # resume from stage 5 (earlier outputs must already be in WORK)
#
# Pretrained models (pinned revisions, downloaded from Hugging Face on first use):
# intfloat/e5-base, intfloat/e5-large (E5 v1) and naver/splade-cocondenser-ensembledistil.
set -euo pipefail
cd "$(dirname "$0")"

WORK=${WORK:-work}
OUT=${OUT:-outputs/2025320513_final.csv}
START=${START:-1}
LARGE="--base-model intfloat/e5-large --base-revision 4dc6d853a804b9c8886ede6dda8a073b7dc08a81"
P="python src/pipeline.py --work-dir $WORK"
T="python src/tune_meta.py"
META="--gammas 4 4 4 0 0"           # metadata twin: review-year, helpful-vote, verified-share gaps
mkdir -p outputs logs "$WORK/val" "$WORK/full"
stage() { [ "$1" -ge "$START" ]; }

# 1. E5-base dual encoder on 16,000 training sets (4,000 held out); its retrieval gives hard negatives.
if stage 1; then
$P encoder  --split val --name r1                        > logs/r1_encoder.log 2>&1
$P retrieve --split val --name r1                        > logs/r1_retrieve.log 2>&1
$P mine     --split val --name r1                        > logs/r1_mine.log 2>&1
python src/make_full_neg.py --ret "$WORK/val/r1_ret.npz" --mined "$WORK/val/r1_neg.json" \
            --out "$WORK/full/r1all_neg.json"            > logs/r1_fullneg.log 2>&1
fi

# 2. E5-base with hard negatives and a review-set pair loss; confident predictions on unlabeled
#    review sets become pseudo-labels.
if stage 2; then
$P encoder  --split val --name r3 --pair-weight 0.5 --negatives "$WORK/val/r1_neg.json" > logs/r3_encoder.log 2>&1
$P retrieve --split val --name r3                        > logs/r3_retrieve.log 2>&1
$P final    --split val --name r3 --rerank-k 100 --col-temperatures 0.05 --col-weights 1 > logs/r3_final.log 2>&1
$P pseudo   --split val --name r3 --rerank-k 100 --col-temperatures 0.05 --col-weights 1 --pseudo-threshold 0.8 > logs/r3_pseudo.log 2>&1
fi

# 3. E5-base cross-encoder (listwise loss over 1 positive + 7 mined negatives).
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

# 6. Blend of A and B with metadata-aware twin evidence, column (dual-softmax) normalisation over
#    all test queries, cross-encoder rerank of the top 30.
if stage 6; then
$T test --dump "$WORK/full/r5_twdump_test.npz" --dump2 "$WORK/full/r7_twdump_test.npz" --w2 0.5 $META \
        --k 30 --ret-out "$WORK/full/fin_ret.npz" --output outputs/final_noce.csv > logs/final.log 2>&1
ln -sfn ../val/r3_cross "$WORK/full/fin_cross"
$P rerank   --split full --name fin --rerank-k 30        >> logs/final.log 2>&1
$T test --dump "$WORK/full/r5_twdump_test.npz" --dump2 "$WORK/full/r7_twdump_test.npz" --w2 0.5 $META \
        --k 30 --ce-ret "$WORK/full/fin_ret.npz" --ce "$WORK/full/fin_ce.npy" --ce-weight 1 \
        --output outputs/final_v1.csv                    >> logs/final.log 2>&1
python src/check_submission.py outputs/final_v1.csv
fi

# 7. Content ranker (LightGBM LambdaRank over the top 50) with zero-shot SPLADE and review-year
#    features; its score is folded into both encoders' scores, then stage 6 runs again.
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
ln -sfn ../val/r3_cross "$WORK/full/finy_cross"
$P rerank   --split full --name finy --rerank-k 30       >> logs/final_y.log 2>&1
$T test --dump "$WORK/full/r5y_twdump_test.npz" --dump2 "$WORK/full/r7y_twdump_test.npz" --w2 0.5 $META \
        --k 30 --ce-ret "$WORK/full/finy_ret.npz" --ce "$WORK/full/finy_ce.npy" --ce-weight 1 \
        --output outputs/final_v2.csv --pseudo-out "$WORK/full/fin_pseudo.json" \
        --pseudo-threshold 0.8                           >> logs/final_y.log 2>&1
python src/check_submission.py outputs/final_v2.csv
fi

# 8. Self-training round 2: third E5-large encoder (seed 7) on all labeled sets + stage-7
#    pseudo-labels; same content ranker; blend weight 0.33; cross-encoder scores for new top-30 pairs.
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

# 9. Self-training round 3: fourth E5-large encoder (seed 13) on all labeled sets + stage-8
#    pseudo-labels; same content ranker; blend weight 0.5; cross-encoder scores for new top-30 pairs.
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

# 10. Category prior: training sets follow fixed per-category quotas while test queries are close
#     to uniform over the 500 leaf categories, so over-predicted categories are penalised (alpha 5).
if stage 10; then
python src/category_prior.py --submission outputs/final_r9_4way.csv --out "$WORK/full/cat_bias.npy" > logs/category_prior.log 2>&1
$T test $B9 $META --k 30 --ce-ret "$WORK/full/fin9_ret.npz" --ce "$WORK/full/fin9_ce.npy" --ce-weight 1 \
        --cat-bias "$WORK/full/cat_bias.npy" --cat-alpha 5 --output "$OUT" >> logs/category_prior.log 2>&1
python src/check_submission.py "$OUT"
fi

# 11. Self-training round 4: fifth E5-large encoder (seed 21) on all labeled sets + stage-9
#     pseudo-labels; blend weight 0.2; cross-encoder scores for new top-30 pairs; category prior
#     recomputed on the new ranking (alpha 4). Final output.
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
