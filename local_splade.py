"""Encode catalog passages and review-set queries with SPLADE (learned sparse retrieval) on MPS/CPU.

Checkpoint: naver/splade-cocondenser-ensembledistil, pinned revision. Its model card lists MS MARCO
passage ranking as the training data (base: Luyu/co-condenser-marco); no Amazon data is mentioned.
No fine-tuning here: the scores are an extra lexical-semantic feature for content_ltr.py.

    w_j = max_tokens log(1 + relu(MLM logit_j))      (vocabulary-sized, mostly zero)

Output: scipy CSR matrix (.npz), one row per text.

    python local_splade.py --kind catalog --out ~/bda_artifacts/splade/catalog.npz
    python local_splade.py --kind val3    --out ~/bda_artifacts/splade/val3.npz    # first 3 reviews (dump order)
    python local_splade.py --kind test    --out ~/bda_artifacts/splade/test.npz
"""
import argparse
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

import dense_retrieval as dr
import pipeline as pl

MODEL = "naver/splade-cocondenser-ensembledistil"
REVISION = "49cf4c7b0db5b870a401ddf5e2669993ef3699c7"


def texts_for(kind, data_dir, words):
    catalog, train, test = pl.load_data(data_dir)
    if kind == "catalog":
        return [dr.product_passage(item) for item in catalog]
    if kind == "val3":  # same query text as the validation twin dumps: the first 3 reviews
        _, val_q, _ = pl.split_queries(train, test, "val")
        return [pl.subset_query(q, 0, 3, words) for q in val_q]
    return pl.query_texts(test, words)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=("catalog", "val3", "test"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--words-per-review", type=int, default=80)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--min-weight", type=float, default=0.0, help="drop smaller weights to save space")
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    texts = texts_for(args.kind, args.data_dir, args.words_per_review)[:args.limit]
    max_length = args.max_length or (256 if args.kind == "catalog" else 512)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForMaskedLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float16 if args.fp16 else torch.float32).to(device).eval()

    order = np.argsort([-len(t) for t in texts])
    rows = [None] * len(texts)
    started = time.time()
    with torch.inference_mode():
        for n, start in enumerate(range(0, len(texts), args.batch_size)):
            idx = order[start:start + args.batch_size]
            batch = tok([texts[i] for i in idx], max_length=max_length, padding=True, truncation=True,
                        return_tensors="pt").to(device)
            logits = model(**batch).logits
            w = torch.log1p(torch.relu(logits)) * batch["attention_mask"].unsqueeze(-1)
            w = w.max(dim=1).values.float().cpu()
            for r, i in enumerate(idx):
                nz = torch.nonzero(w[r] > args.min_weight).squeeze(1)
                rows[i] = (nz.numpy(), w[r, nz].numpy())
            if n % 100 == 0:
                print(f"{start + len(idx)}/{len(texts)} {time.time() - started:.0f}s", flush=True)
    indptr = np.cumsum([0] + [len(c) for c, _ in rows])
    mat = sp.csr_matrix((np.concatenate([v for _, v in rows]).astype(np.float32),
                         np.concatenate([c for c, _ in rows]), indptr),
                        shape=(len(texts), model.config.vocab_size))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sp.save_npz(args.out, mat)
    print(f"Saved {mat.shape} nnz/row={mat.nnz / len(texts):.0f} to {args.out} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
