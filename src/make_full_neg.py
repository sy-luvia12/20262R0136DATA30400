"""Hard negatives for all 20,000 training queries from a validation-mode retrieval run.

pipeline.py mine only covers the 16,000 training-split queries; the 4,000 held-out queries
were retrieved as evaluation queries (eval_idx). Both are labeled training data, so their
negatives are their retrieved products minus the gold product.

  python src/make_full_neg.py --ret work/val/r1_ret.npz --mined work/val/r1_neg.json --out work/full/r1all_neg.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ret", type=Path, required=True)
ap.add_argument("--mined", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--data-dir", type=Path, default=Path("data"))
ap.add_argument("--depth", type=int, default=50)
args = ap.parse_args()

catalog = json.loads((args.data_dir / "catalog.json").read_text())
train = json.loads((args.data_dir / "train_gold.json").read_text())
index = {item["item_id"]: n for n, item in enumerate(catalog)}
gold = {q["query_id"]: index[q["item_id"]] for q in train}
mined = json.loads(args.mined.read_text())
data = np.load(args.ret)
for qid, row in zip(data["eval_qid"], data["eval_idx"]):
    mined[str(qid)] = [int(i) for i in row if i != gold[str(qid)]][:args.depth]
assert set(mined) == set(gold), "every training query needs negatives"
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(mined))
print(f"Negatives for {len(mined):,} queries -> {args.out}")
