"""Recall@k of SPLADE on the validation queries (first 3 reviews), from local_splade.py matrices.

    python experiments/splade/splade_eval.py --queries val3.npz --catalog catalog.npz
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2] / "src"))  # shared modules live in src/
import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import pipeline as pl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    args = p.parse_args()
    catalog, train, test = pl.load_data(args.data_dir)
    _, val_q, _ = pl.split_queries(train, test, "val")
    index = {item["item_id"]: n for n, item in enumerate(catalog)}
    gold = np.array([index[q["item_id"]] for q in val_q])
    Q, P = sp.load_npz(args.queries), sp.load_npz(args.catalog).tocsr()
    ranks = []
    for b in range(0, Q.shape[0], 500):
        s = (Q[b:b + 500] @ P.T).toarray()
        g = s[np.arange(len(s)), gold[b:b + 500]]
        ranks.append((s > g[:, None]).sum(1))
    r = np.concatenate(ranks)
    print(" ".join(f"R@{k}={np.mean(r < k):.5f}" for k in (1, 10, 50, 200)), flush=True)


if __name__ == "__main__":
    main()
