"""Validation check: does scoring each review separately help the product (catalog) side?

Uses the no-twin half of the validation split (5-review queries, products never seen in
training) so the result is not mixed up with twin matching. Candidates are the top-K products
of the set embedding; each candidate gets the set cosine plus a weighted aggregate of the
five per-review cosines.

    python experiments/perreview_val.py --emb work/emb --tag r5
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1] / "src"))  # shared modules live in src/
import argparse
import random
from pathlib import Path

import numpy as np
import torch

import dense_retrieval as dr
import pipeline as pl


def recall(top, gold, k):
    return float((top[:, :k] == gold[:, None]).any(1).float().mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--emb", type=Path, required=True)
    p.add_argument("--tag", default="r5")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--k", type=int, default=200)
    args = p.parse_args()
    e = args.emb.expanduser()

    catalog, train, test = pl.load_data(args.data_dir)
    _, val_q, _ = pl.split_queries(train, test, "val")
    index = {item["item_id"]: n for n, item in enumerate(catalog)}
    twinned = set(random.Random(dr.SEED).sample(range(len(val_q)), len(val_q) // 2))
    keep = np.array([n not in twinned for n in range(len(val_q))])
    gold = torch.as_tensor([index[q["item_id"]] for q in val_q])[keep]

    P = torch.from_numpy(np.load(e / f"{args.tag}_catalog.npy")).float()
    S = torch.from_numpy(np.load(e / f"{args.tag}_val_sets.npy")).float()[keep]
    R = torch.from_numpy(np.load(e / f"{args.tag}_val_reviews.npy")).float().view(len(val_q), 5, -1)[keep]

    s_set = S @ P.T
    base_s, cand = torch.topk(s_set, args.k, dim=1)
    print(f"no-twin queries={len(gold)} set-only R@10={recall(cand, gold, 10):.5f} "
          f"R@50={recall(cand, gold, 50):.5f} R@{args.k}={recall(cand, gold, args.k):.5f}")

    Pc = P[cand]                                   # (n, k, d)
    rev = torch.einsum("nrd,nkd->nkr", R, Pc)       # per-review cosine to each candidate
    meanp = R.mean(1)
    aggs = {
        "mean": rev.mean(2),
        "max": rev.max(2).values,
        "top3": rev.topk(3, dim=2).values.mean(2),
        "min": rev.min(2).values,
        "meanvec": torch.einsum("nd,nkd->nk", torch.nn.functional.normalize(meanp, dim=1), Pc),
    }
    for t in (0.02, 0.05):
        aggs[f"lse{t}"] = t * torch.logsumexp(rev / t, dim=2)
    # per-review rank share: how many reviews put this candidate in their own top-10 among candidates
    rk = rev.argsort(1, descending=True).argsort(1)
    aggs["votes10"] = (rk < 10).float().mean(2)

    def ranked(score):
        return torch.gather(cand, 1, score.argsort(1, descending=True))

    for name, agg in aggs.items():
        print(f"{name:8s} alone R@10={recall(ranked(agg), gold, 10):.5f}", end=" |")
        best = max((recall(ranked(base_s + w * agg), gold, 10), w) for w in (0.1, 0.25, 0.5, 1, 2))
        print(f" set+w*agg best R@10={best[0]:.5f} (w={best[1]})")


if __name__ == "__main__":
    main()
