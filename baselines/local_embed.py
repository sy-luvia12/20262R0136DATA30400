"""Embed catalog passages and review texts with an E5 v1 encoder (CUDA, Apple MPS or CPU).

--model is a Hugging Face model id (with --revision) or a fine-tuned model folder.
Embeddings are L2-normalised mean-pooled vectors saved as float16 .npy files.

    python baselines/local_embed.py --model work/r5_large_val --kind catalog --out emb/r5_catalog.npy
    python baselines/local_embed.py --model work/r5_large_val --kind val_reviews --out emb/r5_val_rev.npy
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1] / "src"))  # shared modules live in src/
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

import dense_retrieval as dr
import pipeline as pl

KINDS = ("catalog", "val_sets", "val_reviews", "train_sets", "train_reviews", "test_sets", "test_reviews")


def texts_for(kind, data_dir, words):
    catalog, train, test = pl.load_data(data_dir)
    if kind == "catalog":
        return [dr.product_passage(item) for item in catalog], "passage: "
    train_q, val_q, _ = pl.split_queries(train, test, "val")
    group, unit = kind.split("_")
    queries = {"val": val_q, "train": train_q, "test": test}[group]  # train = validation-mode labeled index
    if unit == "sets":
        return pl.query_texts(queries, words), "query: "
    # one text per review, in query order (5 per query)
    return [dr.review_query({"reviews": [r]}, words) for q in queries for r in q["reviews"]], "query: "


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--revision", default=None, help="model revision when --model is a Hugging Face id")
    p.add_argument("--kind", choices=KINDS, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--words-per-review", type=int, default=80)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--limit", type=int, default=None, help="embed only the first N texts (speed test)")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    texts, prefix = texts_for(args.kind, args.data_dir, args.words_per_review)
    if args.limit:
        texts = texts[:args.limit]
    max_length = args.max_length or (384 if args.kind == "catalog" else 512)
    tok = AutoTokenizer.from_pretrained(str(args.model.expanduser()), revision=args.revision)
    model = AutoModel.from_pretrained(str(args.model.expanduser()), revision=args.revision, dtype=torch.float16).to(device).eval()

    order = np.argsort([-len(t) for t in texts])
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float16)
    started = time.time()
    with torch.inference_mode():
        for n, start in enumerate(range(0, len(texts), args.batch_size)):
            idx = order[start:start + args.batch_size]
            batch = tok([prefix + texts[i] for i in idx], max_length=max_length, padding=True,
                        truncation=True, return_tensors="pt").to(device)
            out[idx] = dr.pooled_embeddings(model, batch).cpu().numpy().astype(np.float16)
            if n % 50 == 0:
                print(f"{start + len(idx)}/{len(texts)} {time.time() - started:.0f}s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, out)
    print(f"Saved {out.shape} to {args.out} in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
