"""Zero-shot ColBERTv2 late-interaction scores for the top-K candidates of twin dumps (MPS/CUDA/CPU).

Checkpoint colbert-ir/colbertv2.0 (MIT licence; ColBERTv2, arXiv:2112.01488, trained on MS MARCO
passage ranking), pinned below. No fine-tuning. Query = the review text used by the dumps, document
= product_passage(). Score = sum over query tokens of the max cosine with any document token (MaxSim).

Instead of storing token matrices for the whole catalog, every product that appears in some
candidate list is encoded once and scored right away against the queries that list it.

    python colbert_rerank.py --mode val --dumps ~/bda_artifacts/dumps/val_r5_twdump_val.npz \
        --out ~/bda_artifacts/colbert/val_r5.npy
    python colbert_rerank.py --mode test --dumps r5_test.npz r7_test.npz --out r5.npy r7.npy
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer, BertConfig, BertModel

import dense_retrieval as dr
import pipeline as pl
import stack_ltr as sl

MODEL = "colbert-ir/colbertv2.0"
REVISION = "c1e84128e85ef755c096a95bdb06b47793b13acf"
Q_MARKER, D_MARKER = "[unused0]", "[unused1]"


class ColBERT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel(BertConfig.from_pretrained(MODEL, revision=REVISION), add_pooling_layer=False)
        self.linear = torch.nn.Linear(768, 128, bias=False)
        state = load_file(hf_hub_download(MODEL, "model.safetensors", revision=REVISION))
        missing, unexpected = self.load_state_dict(state, strict=False)
        assert not [k for k in missing if not k.startswith("bert.pooler")], missing
        assert not [k for k in unexpected if not k.startswith(("bert.pooler", "bert.embeddings.position_ids"))], unexpected

    def forward(self, ids, mask):
        h = self.linear(self.bert(input_ids=ids, attention_mask=mask).last_hidden_state)
        return torch.nn.functional.normalize(h, dim=-1) * mask.unsqueeze(-1)


def encode(model, tok, texts, marker, max_length, device, batch_size):
    """Token matrices, each trimmed to its own length, as fp16 tensors on device."""
    out = [None] * len(texts)
    order = np.argsort([-len(t) for t in texts])
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            idx = order[start:start + batch_size]
            t = tok([f"{marker} {texts[i]}" for i in idx], max_length=max_length, truncation=True,
                    padding=True, return_tensors="pt").to(device)
            emb = model(t["input_ids"], t["attention_mask"]).half()
            lens = t["attention_mask"].sum(1).tolist()
            for k, i in enumerate(idx):
                out[i] = emb[k, :lens[k]]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("val", "test"), required=True)
    p.add_argument("--dumps", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, nargs="+", required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--query-length", type=int, default=256)
    p.add_argument("--doc-length", type=int, default=300)
    p.add_argument("--words-per-review", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    assert len(args.dumps) == len(args.out)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = ColBERT().to(device).eval()
    if device != "cpu":
        model = model.half()
    catalog, train, test = pl.load_data(args.data_dir)
    reviews, qids = sl.split_queries(args.mode, train, test)
    dumps = [np.load(d) for d in args.dumps]
    for d in dumps:
        assert list(d["qid"]) == qids
    cands = [d["p_idx"][:, :args.k] for d in dumps]

    started = time.time()
    q_text = [dr.review_query({"reviews": r}, args.words_per_review) for r in reviews]
    Q = encode(model, tok, q_text, Q_MARKER, args.query_length, device, args.batch_size)
    print(f"queries encoded {len(Q):,} {time.time() - started:.0f}s", flush=True)

    where = defaultdict(list)  # product -> [(dump, query, slot)]
    for n, c in enumerate(cands):
        for q, row in enumerate(c):
            for k, j in enumerate(row.tolist()):
                where[j].append((n, q, k))
    products = sorted(where, key=lambda j: -len(dr.product_passage(catalog[j])))
    scores = [np.zeros(c.shape, dtype=np.float32) for c in cands]
    with torch.inference_mode():
        for b, start in enumerate(range(0, len(products), args.batch_size)):
            chunk = products[start:start + args.batch_size]
            D = encode(model, tok, [dr.product_passage(catalog[j]) for j in chunk], D_MARKER,
                       args.doc_length, device, len(chunk))
            for j, dj in zip(chunk, D):
                hits = where[j]
                qs = sorted({q for _, q, _ in hits})
                best = (torch.cat([Q[q] for q in qs]) @ dj.T).max(1).values.float()
                sums = torch.stack([part.sum() for part in best.split([len(Q[q]) for q in qs])]).cpu()
                val = dict(zip(qs, sums.tolist()))
                for n, q, k in hits:
                    scores[n][q, k] = val[q]
            if b % 100 == 0:
                print(f"products {start + len(chunk):,}/{len(products):,} {time.time() - started:.0f}s", flush=True)
    for s, out in zip(scores, args.out):
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, s)
        print(f"Saved {s.shape} to {out}", flush=True)


if __name__ == "__main__":
    main()
