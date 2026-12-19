"""Tail embeddings for catalog passages longer than the encoder limit (Apple MPS or CPU).

product_passage() is cut at 384 tokens, so for about a quarter of the catalog the end of the
description never reaches the encoder. For those products this script embeds a second view:
the passage prefix, title and store (up to 96 tokens) followed by the last tokens of the passage.
Products that fit keep their normal embedding (row copied from --head). The two views can then be
averaged (see tail_eval.py / --tail-weight).

    python tail_embed.py --model ~/bda_artifacts/r5_large_val --head ~/bda_artifacts/emb/r5_catalog.npy \
        --out ~/bda_artifacts/emb/r5_catalog_tail.npy
"""

from __future__ import annotations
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--head", type=Path, required=True, help="normal catalog embeddings (local_embed.py)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--title-tokens", type=int, default=96)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    catalog, _, _ = pl.load_data(args.data_dir)
    tok = AutoTokenizer.from_pretrained(str(args.model.expanduser()))
    model = AutoModel.from_pretrained(str(args.model.expanduser()), dtype=torch.float16).to(device).eval()
    body = args.max_length - 2  # [CLS] ... [SEP]

    views = {}
    for n, item in enumerate(catalog):
        ids = tok("passage: " + dr.product_passage(item), add_special_tokens=False)["input_ids"]
        if len(ids) <= body:
            continue
        head = tok("passage: Title: " + (item.get("title") or "") + " Store: " + (item.get("store") or ""),
                   add_special_tokens=False)["input_ids"][:args.title_tokens]
        views[n] = [tok.cls_token_id] + head + ids[-(body - len(head)):] + [tok.sep_token_id]
    print(f"long passages: {len(views):,} of {len(catalog):,}", flush=True)

    out = np.load(args.head).astype(np.float16)
    rows = sorted(views, key=lambda n: -len(views[n]))
    started = time.time()
    with torch.inference_mode():
        for b, start in enumerate(range(0, len(rows), args.batch_size)):
            idx = rows[start:start + args.batch_size]
            width = max(len(views[n]) for n in idx)
            ids = torch.full((len(idx), width), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for k, n in enumerate(idx):
                ids[k, :len(views[n])] = torch.tensor(views[n])
                mask[k, :len(views[n])] = 1
            batch = {"input_ids": ids.to(device), "attention_mask": mask.to(device)}
            out[idx] = dr.pooled_embeddings(model, batch).cpu().numpy().astype(np.float16)
            if b % 50 == 0:
                print(f"{start + len(idx):,}/{len(rows):,} {time.time() - started:.0f}s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, out)
    np.save(args.out.with_name(args.out.stem + "_rows.npy"), np.array(rows, dtype=np.int64))
    print(f"Saved {out.shape} to {args.out} ({len(rows):,} tail rows) in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
