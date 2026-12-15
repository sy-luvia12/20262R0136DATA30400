"""Cross-encoder scores for a new candidate file, reusing earlier scores (MPS, CUDA or CPU).

When the candidate list changes (e.g. after content_ltr.py), tune_meta.py would give every
(query, product) pair the cross-encoder never saw that query's lowest score. This script scores
only those missing pairs with the same cross-encoder (pipeline.py ce_logits: mean pooling +
linear head), keeps the old scores for the rest, and writes scores aligned with the new file.

    python local_ce_fill.py --ret new_ret.npz --old-ret fin_ret.npz --old-ce fin_ce.npy \
        --model ~/bda_artifacts/r3_cross_base_val --out new_ce.npy
    python local_ce_fill.py ... --check 2000     # rescore 2,000 known pairs, compare with the old scores
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import dense_retrieval as dr
import pipeline as pl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ret", type=Path, required=True)
    p.add_argument("--old-ret", type=Path, required=True)
    p.add_argument("--old-ce", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--k", type=int, default=30)
    p.add_argument("--ce-words-per-review", type=int, default=60)
    p.add_argument("--max-pair-length", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--check", type=int, default=0)
    args = p.parse_args()

    catalog, train, test = pl.load_data(args.data_dir)
    passages = [dr.product_passage(item) for item in catalog]
    queries = pl.query_texts(test, args.ce_words_per_review)
    new_i = np.load(args.ret)["eval_idx"][:, :args.k]
    old_i = np.load(args.old_ret)["eval_idx"]
    old_ce = np.load(args.old_ce)
    old_i = old_i[:, :old_ce.shape[1]]
    assert len(new_i) == len(old_i) == len(queries)

    out = np.full(new_i.shape, np.nan, dtype=np.float32)
    for q in range(len(new_i)):
        lookup = dict(zip(old_i[q].tolist(), old_ce[q].tolist()))
        for j, item in enumerate(new_i[q].tolist()):
            if item in lookup:
                out[q, j] = lookup[item]
    if args.check:
        rng = np.random.RandomState(0)
        known = np.argwhere(~np.isnan(out))
        todo = [tuple(x) for x in known[rng.choice(len(known), args.check, replace=False)]]
    else:
        todo = [tuple(x) for x in np.argwhere(np.isnan(out))]
    print(f"pairs to score: {len(todo):,} of {new_i.size:,}", flush=True)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(args.model.expanduser()))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(args.model.expanduser()), torch_dtype=torch.float16 if device != "cpu" else torch.float32).to(device).eval()
    todo.sort(key=lambda x: -len(queries[x[0]]) - len(passages[new_i[x]]))  # length bucketing
    scores = {}
    started = time.time()
    with torch.inference_mode():
        for n, start in enumerate(range(0, len(todo), args.batch_size)):
            chunk = todo[start:start + args.batch_size]
            tokens = tok([queries[q] for q, _ in chunk], [passages[new_i[q, j]] for q, j in chunk],
                         max_length=args.max_pair_length, truncation="longest_first", padding=True,
                         return_tensors="pt").to(device)
            values = pl.ce_logits(model, tokens).float().squeeze(-1).cpu().numpy()
            scores.update(zip(chunk, values.tolist()))
            if n % 200 == 0:
                print(f"{start + len(chunk):,}/{len(todo):,} {time.time() - started:.0f}s", flush=True)
    if args.check:
        a = np.array([out[x] for x in todo]); b = np.array([scores[x] for x in todo])
        print(f"check: corr {np.corrcoef(a, b)[0, 1]:.5f} mean abs diff {np.abs(a - b).mean():.4f}")
        return
    for x, v in scores.items():
        out[x] = v
    np.save(args.out, out)
    print(f"Saved {out.shape} to {args.out} ({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
