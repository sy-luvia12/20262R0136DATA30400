"""Zero-shot dense retrieval baseline for the report (no fine-tuning).

Embeddings come from baselines/local_embed.py with the pretrained intfloat/e5-large (E5 v1, revision
4dc6d853a804b9c8886ede6dda8a073b7dc08a81): "query: " + the five reviews (80 words each) and
"passage: " + the product text; both mean-pooled and L2-normalised. Each test query gets the 10
catalog products with the highest cosine similarity.

  E5="--model intfloat/e5-large --revision 4dc6d853a804b9c8886ede6dda8a073b7dc08a81"
  python baselines/local_embed.py $E5 --kind test_sets --out work/emb/test_sets.npy
  python baselines/local_embed.py $E5 --kind catalog   --out work/emb/catalog.npy
  python baselines/zeroshot_submit.py --test work/emb/test_sets.npy --catalog work/emb/catalog.npy \
      --output outputs/2025320513_zeroshot.csv
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1] / "src"))  # shared modules live in src/
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", type=Path, default=Path("data"))
ap.add_argument("--test", type=Path, required=True)
ap.add_argument("--catalog", type=Path, required=True)
ap.add_argument("--output", type=Path, required=True)
args = ap.parse_args()

test = json.load(open(args.data_dir / "test_queries.json"))
ids = [p["item_id"] for p in json.load(open(args.data_dir / "catalog.json"))]
q = np.load(args.test).astype(np.float32)
c = np.load(args.catalog).astype(np.float32)
assert len(q) == len(test) and len(c) == len(ids)
top = []
for start in range(0, len(q), 2048):
    sim = q[start:start + 2048] @ c.T
    part = np.argpartition(-sim, 10, axis=1)[:, :10]
    order = np.argsort(-np.take_along_axis(sim, part, 1), axis=1, kind="stable")
    top.append(np.take_along_axis(part, order, 1))
top = np.concatenate(top)
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["query_id"] + [f"item_id_{k}" for k in range(1, 11)])
    for inst, row in zip(test, top):
        w.writerow([inst["query_id"]] + [ids[j] for j in row])
print(f"Saved {len(top):,} rows to {args.output}")
