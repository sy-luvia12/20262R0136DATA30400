# DATA304 Final Project

This repository will contain the reproducible code for the DATA304 final project.
The first baseline ranks catalog products for each query by BM25 similarity between
the concatenated five reviews and product metadata.

## Data

Download the course-provided `project_release.zip` and extract these files into `data/`:

- `catalog.json`
- `train_gold.json`
- `test_queries.json`
- `category_taxonomy.txt`

The data directory is excluded from Git because the course distributes it separately.

## Run the BM25 baseline

The baseline uses Python and NumPy and runs on CPU; it does not require the GPU.

```bash
python3 bm25_baseline.py --mode validate --data-dir data
python3 bm25_baseline.py --mode test --data-dir data --output 2025320513_final.csv
```

Install NumPy first if it is not already available:

```bash
python3 -m pip install numpy
```

Validation uses a deterministic 20% holdout from `train_gold.json` and reports
Recall@10. The test mode writes the Kaggle CSV with columns `query_id` and
`item_id_1` through `item_id_10`. The final Kaggle filename must use the assigned
student ID: `2025320513_final.csv`. Keep iteration files separate, such as
`2025320513_v03.csv`, and use `_final.csv` for the final result.

## Reproducibility

The BM25 baseline is deterministic. It tokenizes product titles, stores, features,
descriptions, and the concatenation of the five review texts. The title and store
are repeated once in the indexed document to give those fields additional weight.

## Experiment log

See [`experiments.md`](experiments.md) for the Korean log of changes, reasons,
validation scores, and Kaggle public scores for each experiment.

## Final pipeline (reproduces the best submission)

Run on the SageMaker GPU notebook (`ml.g6.2xlarge`, one NVIDIA L4) from the repository root,
with the four data files in `data/`:

```bash
python -m pip install -r requirements-gpu.txt
./run_all.sh
```

`run_all.sh` calls the stages of `pipeline.py` in order and writes
`outputs/2025320513_final.csv`, then checks it with `check_submission.py`. Intermediate
files (encoders, candidate lists, scores) go to `$WORK` (default
`/home/ec2-user/SageMaker/work`); logs go to `logs/`. All seeds are fixed in
`dense_retrieval.seed_everything` (random, NumPy, PyTorch, CUDA, cuDNN deterministic).

| Step | Stage | What it does |
|---|---|---|
| 1 | `encoder r1`, `retrieve`, `mine` | Fine-tune `intfloat/e5-base-v2` (pinned revision) as a dual encoder with symmetric in-batch InfoNCE on 16,000 training review sets; keep 4,000 for validation; mine hard negatives |
| 2 | `encoder r3` | Retrain with one mined hard negative per query and a review-set pair loss (3 vs. 2 reviews of the same product) |
| 3 | `pseudo`, `encoder r4` | Add test/held-out review sets whose top-1 prediction is confident (probability ≥ 0.8) as pseudo-labeled pairs and retrain |
| 4 | `twin` | Add evidence from labeled training review sets that resemble the query (softmax over review-set similarity, weight 0.2) |
| 5 | `cross`, `rerank` | Train an E5 cross-encoder with a listwise loss (1 positive + 7 hard negatives) and rescore the top 30 candidates |
| 6 | `final` | Combine scores with a row softmax and a column softmax over all test queries (dual-softmax), write top 10 |

Validation numbers for every step and the Kaggle public score of each submission are in
[`experiments.md`](experiments.md).

### Data and model rules

- Only the course files in `data/` are used. Test reviews are used without labels.
- `intfloat/e5-base-v2` is pre-trained on CCPairs and MS MARCO / NQ / NLI, not on Amazon
  product data; it is fine-tuned here only on `train_gold.json`.
- No external LLM API is called; no review text leaves the notebook.

## Earlier GPU experiments (dense_retrieval.py)

Run `dense_retrieval.py` from the SageMaker notebook after placing the four course
data files in `data/` and installing `requirements-gpu.txt`.

```bash
python -m pip install -r requirements-gpu.txt
python dense_retrieval.py --mode dense_validate --data-dir data
python dense_retrieval.py --mode finetune_validate --data-dir data --epochs 1
python dense_retrieval.py --mode hybrid_validate --data-dir data --epochs 1
python dense_retrieval.py --mode ltr_validate --data-dir data --epochs 1
python dense_retrieval.py --mode stage2_validate --data-dir data --epochs 1
python dense_retrieval.py --mode review_mean_validate --data-dir data --epochs 1
python dense_retrieval.py --mode finetune_validate --data-dir data --epochs 1 \
  --words-per-review 100
python dense_retrieval.py --mode submit --data-dir data --epochs 1 \
  --output outputs/2025320513_final.csv
python dense_retrieval.py --mode stage2_submit --data-dir data --epochs 1 \
  --output outputs/2025320513_v03.csv
```

The dense experiment requires the assigned SageMaker CUDA GPU. It uses the pinned
`intfloat/e5-base-v2` model revision and keeps its model cache under
`/home/ec2-user/SageMaker/hf` so the cache survives instance stops.
