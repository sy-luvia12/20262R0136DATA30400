#!/usr/bin/env bash
# SPLADE fine-tuning on a Kaggle GPU notebook (T4), end to end. Run from the repository root, with
# the two mined-negative files there; DATA = the competition data folder (catalog.json, ...).
#   bash experiments/splade/kaggle_splade.sh /kaggle/input/<competition> /kaggle/working/out
set -euo pipefail
DATA=$1; OUT=$2; mkdir -p "$OUT/val" "$OUT/full"
E="python src/local_splade.py --fp16 --batch-size 64 --data-dir $DATA"

# 1. validation run: 16,000 training sets; R@10 on the 4,000 held-out sets (first 3 reviews)
python experiments/splade/splade_train.py --grad-checkpointing --split val --negatives val_r3_neg.json --data-dir "$DATA" --out "$OUT/ft_val"
for k in val3 catalog val_rest trainval_sets; do $E --model "$OUT/ft_val/model" --kind $k --out "$OUT/val/$k.npz"; done
python experiments/splade/splade_eval.py --queries "$OUT/val/val3.npz" --catalog "$OUT/val/catalog.npz" --data-dir "$DATA" | tee "$OUT/val/recall.txt"

# 2. full run: all 20,000 sets, for the test set
python experiments/splade/splade_train.py --grad-checkpointing --split full --negatives full_r1all_neg.json --data-dir "$DATA" --out "$OUT/ft_full"
for k in test catalog train_sets; do $E --model "$OUT/ft_full/model" --kind $k --out "$OUT/full/$k.npz"; done
echo done
