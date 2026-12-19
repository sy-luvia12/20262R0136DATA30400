"""Category prior correction for the test ranking (tune_meta.py --cat-bias).

The training sets follow fixed per-category quotas (350 leaf categories x 20 sets, 100 x 35, 50 x 190),
while the test queries look close to uniform over the 500 leaves (about 19,858 / 500 = 40 each).
1. Leaf category for every catalog product: the true label for labeled products, otherwise a TF-IDF
   LinearSVC trained on the labeled products' passages (held-out leaf accuracy about 0.80).
2. Count each category's top-1 predictions in a submission CSV.
3. Per product: bias = 0.02 * log((40 + 5) / (count + 5)) for its category (0.02 is one nat at the
   row temperature in tune_meta.final_scores); --group averages the counts over the three quota groups.

  python src/category_prior.py --submission outputs/2025320513_final.csv --out work/bias_cat.npy
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from dense_retrieval import load_json, product_passage

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", type=Path, default=Path("data"))
ap.add_argument("--submission", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--group", action="store_true", help="one bias per quota group instead of per category")
ap.add_argument("--smooth", type=float, default=5.0)
args = ap.parse_args()

train = load_json(args.data_dir / "train_gold.json")
catalog = load_json(args.data_dir / "catalog.json")
by_id = {p["item_id"]: p for p in catalog}
cats = sorted({q["category_path"] for q in train})
ci = {c: k for k, c in enumerate(cats)}
y = np.array([ci[q["category_path"]] for q in train])
labeled = dict(zip((q["item_id"] for q in train), y))

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True, dtype=np.float32)
x = vec.fit_transform([product_passage(by_id[q["item_id"]]) for q in train])
pred = LinearSVC(C=1.0).fit(x, y).predict(vec.transform([product_passage(p) for p in catalog]))
item_cat = np.array([labeled.get(p["item_id"], pred[k]) for k, p in enumerate(catalog)])

index = {p["item_id"]: k for k, p in enumerate(catalog)}
with args.submission.open() as f:
    top1 = [index[row["item_id_1"]] for row in csv.DictReader(f)]
count = np.bincount(item_cat[top1], minlength=len(cats)).astype(float)
quota = np.bincount(y, minlength=len(cats))
for g in sorted(set(quota)):
    print(f"train quota {g}: {np.sum(quota == g)} categories, test top-1 per category {count[quota == g].mean():.1f}")
if args.group:
    count = np.array([count[quota == g].mean() for g in quota])
target = len(top1) / len(cats)
bias = 0.02 * np.log((target + args.smooth) / (count + args.smooth))
args.out.parent.mkdir(parents=True, exist_ok=True)
np.save(args.out, bias[item_cat].astype(np.float32))
print(f"Saved per-product bias to {args.out}")
