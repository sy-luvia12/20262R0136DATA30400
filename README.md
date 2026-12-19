# DATA304 Final Project

This repository contains the code that reproduces the final Kaggle submission for the DATA304
review-to-product matching task (`outputs/2025320513_final.csv`, public Recall@10 0.87350), as
well as the BM25 and dense-retrieval baselines reported in the report.

## Repository layout

```
run_all.sh            entry point: reproduces outputs/2025320513_final.csv
reproduce_final.sh    rebuilds the final CSV from the released intermediate files (CPU)
requirements.txt      CPU baseline (NumPy)
requirements-gpu.txt  final pipeline (Transformers, LightGBM, scikit-learn; needs CUDA PyTorch)
src/                  final pipeline and shared modules
baselines/            zero-shot E5 baseline used in the report
experiments/          experiments that were not adopted (ablations in the report)
docs/experiments.md   experiment log (in Korean)
```

All commands below are run from the repository root.

## Data

Download the course-provided `project_release.zip` and extract these files into `data/`:

- `catalog.json`
- `train_gold.json`
- `test_queries.json`
- `category_taxonomy.txt`

The data directory is excluded from Git because the course distributes it separately.

## Final pipeline (reproduces the best submission)

Requirements: a CUDA GPU with at least 24 GB of memory, PyTorch with CUDA, and the four data
files in `data/`. The full run takes about 25 hours.

```bash
python -m pip install -r requirements-gpu.txt
./run_all.sh
```

`run_all.sh` runs the scripts in `src/` stage by stage, writes `outputs/2025320513_final.csv`, and
checks it with `src/check_submission.py`.

- Intermediate files (fine-tuned models, candidate lists, scores) go to `work/`; set `WORK=...` to
  use another folder. Logs go to `logs/`.
- `START=n ./run_all.sh` resumes from stage n when the earlier stages' files are in `WORK`.
- The pretrained models are downloaded from Hugging Face on first use (standard Hugging Face
  cache; set `HF_HOME` to move it).
- All seeds are fixed in `seed_everything` in `src/dense_retrieval.py` (random, NumPy, PyTorch,
  CUDA, cuDNN deterministic). The submitted file was produced with stages 1-7 on one NVIDIA L4
  (24 GB) and stages 8-11 on two NVIDIA T4; scores can differ slightly on other GPU types.

| Stage | Scripts | What it does |
|---|---|---|
| 1 | `pipeline.py encoder/retrieve/mine r1` | Fine-tune `intfloat/e5-base` (E5 v1, pinned revision) as a dual encoder with symmetric in-batch InfoNCE on 16,000 training review sets (4,000 held out); mine hard negatives |
| 2 | `pipeline.py encoder/final/pseudo r3` | Retrain with one hard negative per query and a review-set pair loss; confident predictions (p ≥ 0.8) on unlabeled review sets become pseudo-labels |
| 3 | `pipeline.py cross r3` | E5-base cross-encoder, listwise loss over 1 positive + 7 mined negatives |
| 4 | `pipeline.py encoder/twin r5`, `tune_meta.py val` | `intfloat/e5-large` (E5 v1) dual encoder on 16,000 sets + pseudo-labels; twin evidence from similar labeled review sets with metadata gaps (review year, helpful votes, verified share) |
| 5 | `pipeline.py encoder/twin r7` | Same E5-large encoder trained on all 20,000 labeled sets |
| 6 | `tune_meta.py test`, `pipeline.py rerank` | Blend r5 and r7 (0.5), column (dual-softmax) normalisation over all test queries, cross-encoder rerank of the top 30 → `outputs/final_v1.csv` (Kaggle 0.85305) |
| 7 | `local_splade.py`, `content_ltr.py`, stage-6 tools | LightGBM LambdaRank over the top 50 with content features (BM25, category, store, numbers), zero-shot SPLADE match, and review-time features (ridge model predicting a product's review year from its text; observed year for labeled products); folded into both dumps, then blend + cross-encoder again → `outputs/final_v2.csv` (Kaggle 0.86151) |
| 8 | `pipeline.py encoder/twin r8`, `content_ltr.py`, `tune_meta.py --dump3` | Self-training round 2: third E5-large encoder (seed 7) on all labeled sets + 12,871 confident stage-7 predictions; same content ranker; three-way blend (r8 weight 0.33); cross-encoder scores for the new top-30 pairs (Kaggle 0.86594); its confident predictions (13,012) are the next pseudo-labels |
| 9 | `pipeline.py encoder/twin r9`, `content_ltr.py`, `tune_meta.py --dump4` | Self-training round 3: fourth E5-large encoder (seed 13) on all labeled sets + the stage-8 pseudo-labels; same content ranker; four-way blend (r9 weight 0.5); cross-encoder scores for the new top-30 pairs → `outputs/final_r9_4way.csv` (Kaggle 0.86927) |
| 10 | `category_prior.py`, `tune_meta.py --cat-bias` | Category prior correction: training sets follow fixed per-category quotas (20/35/190) but test queries are close to uniform (~40 per leaf); leaf category per product (true label or TF-IDF LinearSVC), top-1 counts per category, bias alpha·0.02·log(45/(count+5)) added after the cross-encoder (alpha 5) → Kaggle 0.87229 |
| 11 | `pipeline.py encoder/twin r10`, `content_ltr.py`, `tune_meta.py --dump5`, `category_prior.py` | Self-training round 4: fifth E5-large encoder (seed 21) on all labeled sets + 13,187 confident stage-9 predictions; same content ranker; five-way blend (r10 weight 0.2); cross-encoder scores for the new top-30 pairs; category prior recomputed on the five-way ranking (alpha 4) → `outputs/2025320513_final.csv` (Kaggle **0.87350**) |

Validation numbers for every step and the Kaggle public score of each submission are in
[`docs/experiments.md`](docs/experiments.md).

## Released intermediate files

The fine-tuned models and the intermediate files of the submitted run are too large for Git and
are shared separately:

**Download:** [`bda_final_artifacts.zip`](https://drive.google.com/drive/folders/1fjv1DszVxn1phf2kC-yz9OI37rYpxfjU) (2.1 GB, Google Drive, MD5 `81ff68e565a52c7d2a74ccf3125b81eb`)

Extract it in the repository root. This creates `work/` in the layout `run_all.sh` uses, with
`work/MD5SUMS` for checking the files. With the course data in `data/` (see [Data](#data)), the final
submission can then be rebuilt on CPU in about a minute. The script runs the last command of stage 11 on the saved files:

```bash
python -m pip install -r requirements.txt   # NumPy only
./reproduce_final.sh   # writes outputs/2025320513_final.csv, identical to the submitted file
```

| File in `work/` | Contents |
|---|---|
| `full/r{5,7,8,9,10}y_twdump_test.npz` | Test candidates and scores of the five E5-large encoders after the content ranker (stages 7-11) |
| `full/fin10_ret.npz`, `full/fin10_ce.npy` | Cross-encoder scores for the five-way top-30 pairs (stage 11) |
| `full/cat_bias10.npy` | Category prior bias (stage 11) |
| `val/r3_pseudo.json`, `full/fin_pseudo.json`, `full/fin8_pseudo.json`, `full/fin9_pseudo.json` | Pseudo-labels of each self-training round |
| `full/r1all_neg.json`, `val/r5_twdump_val.npz`, `splade/` | Hard negatives, validation dump for the content ranker, zero-shot SPLADE vectors |
| `val/r3_cross/`, `val/r5/`, `full/r7/` | Fine-tuned cross-encoder and E5-large dual encoders A and B (fp16 safetensors) |

The fine-tuned weights of the encoders from rounds 2-4 (r8, r9, r10) were not kept; their test
dumps above are what the final blend uses.

## Data and model rules

- Only the course files in `data/` are used. Test reviews are used without labels.
- Pretrained models, all with documented training data and none trained on Amazon review data:
  `intfloat/e5-base` and `intfloat/e5-large` (E5 v1, arXiv:2212.03533: CCPairs, MS MARCO, NQ,
  NLI), and `naver/splade-cocondenser-ensembledistil` (MS MARCO passage ranking). Revisions are
  pinned in the code. E5 v2 models are not used in the final pipeline.
- No LLM is used anywhere in the pipeline, and no external API is called.

## BM25 baseline

The baseline uses only Python and NumPy and runs on CPU.

```bash
python3 -m pip install numpy
python3 src/bm25_baseline.py --mode validate --data-dir data
python3 src/bm25_baseline.py --mode test --data-dir data --output outputs/2025320513_bm25.csv
```

Validation uses a deterministic 20% holdout from `train_gold.json` and reports Recall@10. Test
mode writes a Kaggle CSV with the columns `query_id` and `item_id_1` to `item_id_10`.

The baseline is deterministic. It tokenizes product titles, stores, features, descriptions and
the concatenation of the five review texts; the title and store are repeated once in the
indexed document to give those fields additional weight.

## Zero-shot dense baseline (`baselines/`)

Pretrained E5-large v1 without fine-tuning: each test query gets the 10 products with the highest
cosine similarity (Kaggle public 0.47205).

```bash
E5="--model intfloat/e5-large --revision 4dc6d853a804b9c8886ede6dda8a073b7dc08a81"
python baselines/local_embed.py $E5 --kind test_sets --out work/emb/test_sets.npy
python baselines/local_embed.py $E5 --kind catalog   --out work/emb/catalog.npy
python baselines/zeroshot_submit.py --test work/emb/test_sets.npy --catalog work/emb/catalog.npy \
  --output outputs/2025320513_zeroshot.csv
```

## Dense-retrieval experiments (`src/dense_retrieval.py`, not part of the final pipeline)

Earlier dense, hybrid and learning-to-rank experiments reported in the report. They need a CUDA
GPU and the four data files in `data/`.

```bash
python -m pip install -r requirements-gpu.txt
python src/dense_retrieval.py --mode dense_validate --data-dir data
python src/dense_retrieval.py --mode finetune_validate --data-dir data --epochs 1
python src/dense_retrieval.py --mode hybrid_validate --data-dir data --epochs 1
python src/dense_retrieval.py --mode ltr_validate --data-dir data --epochs 1
python src/dense_retrieval.py --mode stage2_validate --data-dir data --epochs 1
python src/dense_retrieval.py --mode review_mean_validate --data-dir data --epochs 1
python src/dense_retrieval.py --mode finetune_validate --data-dir data --epochs 1 \
  --words-per-review 100
python src/dense_retrieval.py --mode submit --data-dir data --epochs 1 \
  --output outputs/2025320513_dense.csv
python src/dense_retrieval.py --mode stage2_submit --data-dir data --epochs 1 \
  --output outputs/2025320513_dense_stage2.csv
```

## Experiment log

[`docs/experiments.md`](docs/experiments.md) (in Korean) records every change, its motivation, the
validation score and the Kaggle public score.
