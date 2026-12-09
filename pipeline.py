"""Final retrieval pipeline for the DATA304 project (GPU required).

Stages (each writes its result under --work-dir so later stages can be re-run alone):
  encoder   fine-tune E5-base-v2 as a dual encoder (in-batch + mined hard negatives)
  retrieve  encode catalog and queries; save top-K candidates and cosine scores
  mine      turn retrieved training candidates into hard-negative lists
  cross     fine-tune a cross-encoder reranker with a listwise loss on hard negatives
  rerank    score evaluation candidates with the cross-encoder
  final     combine scores, exclude products already linked to training reviews,
            normalise scores across queries, then evaluate or write the Kaggle CSV

--split val  : encoder/reranker see 16,000 training queries; the seed-42 4,000 are held out.
--split full : all 20,000 training queries are used; evaluation queries are the test set.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

import dense_retrieval as dr

MODEL_NAME = dr.MODEL_NAME
MODEL_REVISION = dr.MODEL_REVISION


# ----------------------------------------------------------------------------- data

def load_data(data_dir: Path):
    catalog = dr.load_json(data_dir / "catalog.json")
    train = dr.load_json(data_dir / "train_gold.json")
    test = dr.load_json(data_dir / "test_queries.json")
    assert len(catalog) == 50_000 and len(train) == 20_000 and len(test) == 19_858
    return catalog, train, test


def split_queries(train, test, split: str):
    """Return (training queries, evaluation queries, extra unlabeled queries)."""
    if split == "val":
        train_idx, valid_idx = dr.make_split(train, 0.2, dr.SEED)
        return [train[i] for i in train_idx], [train[i] for i in valid_idx], test
    return list(train), list(test), []


def query_texts(queries, words_per_review: int):
    return [dr.review_query(q, words_per_review) for q in queries]


def work_path(args, name: str) -> Path:
    path = args.work_dir / args.split / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# ----------------------------------------------------------------------------- encoder

def load_bi_encoder(path: str | Path | None, cache_dir: Path):
    source = str(path) if path else MODEL_NAME
    kwargs = {} if path else {"revision": MODEL_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, cache_dir=str(cache_dir), **kwargs)
    model = AutoModel.from_pretrained(source, cache_dir=str(cache_dir), **kwargs).cuda()
    return tokenizer, model


def embed(texts, prefix, tokenizer, model, max_length, batch_size=256):
    model.eval()
    order = np.argsort([-len(t) for t in texts])  # length bucketing for speed
    out = torch.empty((len(texts), model.config.hidden_size), dtype=torch.float16, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(texts), batch_size):
            idx = order[start:start + batch_size]
            tokens = tokenizer([prefix + texts[i] for i in idx], max_length=max_length,
                               padding=True, truncation=True, return_tensors="pt").to("cuda")
            out[torch.as_tensor(idx, device="cuda")] = dr.pooled_embeddings(model, tokens).half()
    return out


def train_encoder(args):
    dr.seed_everything(args.seed)
    catalog, train, test = load_data(args.data_dir)
    train_q, _, _ = split_queries(train, test, args.split)
    index = {item["item_id"]: n for n, item in enumerate(catalog)}
    passages = [dr.product_passage(item) for item in catalog]
    queries = query_texts(train_q, args.words_per_review)
    gold = [index[q["item_id"]] for q in train_q]
    negatives = None
    if args.negatives:
        mined = json.loads(Path(args.negatives).read_text())
        negatives = [mined[q["query_id"]] for q in train_q]

    tokenizer, model = load_bi_encoder(None, args.cache_dir)
    model.gradient_checkpointing_enable()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    steps_per_epoch = len(queries) // args.batch_size
    total = steps_per_epoch * args.epochs
    warmup = max(1, int(0.06 * total))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))
    rng = random.Random(args.seed)
    step, started = 0, time.time()
    for epoch in range(args.epochs):
        order = list(range(len(queries)))
        rng.shuffle(order)
        running = 0.0
        for start in range(0, steps_per_epoch * args.batch_size, args.batch_size):
            batch = order[start:start + args.batch_size]
            items = [gold[i] for i in batch]
            if negatives is not None:
                taken = set(items)
                for i in batch:  # one hard negative per query, never another query's positive
                    pool = [n for n in negatives[i][args.neg_skip:args.neg_depth] if n not in taken]
                    choice = rng.choice(pool) if pool else rng.randrange(len(passages))
                    taken.add(choice)
                    items.append(choice)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q_tok = tokenizer(["query: " + queries[i] for i in batch], max_length=args.max_query_length,
                                  padding=True, truncation=True, return_tensors="pt").to("cuda")
                p_tok = tokenizer(["passage: " + passages[i] for i in items], max_length=args.max_product_length,
                                  padding=True, truncation=True, return_tensors="pt").to("cuda")
                q = dr.pooled_embeddings(model, q_tok)
                p = dr.pooled_embeddings(model, p_tok)
            logits = q @ p.T / args.temperature
            labels = torch.arange(len(batch), device="cuda")
            loss = F.cross_entropy(logits, labels)
            # symmetric term: each positive product should also pick its own review set
            loss = loss + 0.5 * F.cross_entropy(logits[:, :len(batch)].T, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            running += loss.item()
            if step % 100 == 0:
                print(f"epoch {epoch + 1} step {step}/{total} loss {running / 100:.4f} "
                      f"{time.time() - started:.0f}s", flush=True)
                running = 0.0
    out = work_path(args, args.name)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print(f"Saved encoder to {out}", flush=True)


def retrieve(args):
    catalog, train, test = load_data(args.data_dir)
    train_q, eval_q, extra_q = split_queries(train, test, args.split)
    tokenizer, model = load_bi_encoder(work_path(args, args.name), args.cache_dir)
    started = time.time()
    items = embed([dr.product_passage(item) for item in catalog], "passage: ", tokenizer, model,
                  args.max_product_length)
    print(f"Catalog embedded in {time.time() - started:.0f}s", flush=True)
    index = {item["item_id"]: n for n, item in enumerate(catalog)}
    seen = torch.zeros(len(catalog), dtype=torch.bool, device="cuda")
    seen[[index[q["item_id"]] for q in train_q]] = True
    result = {}
    for label, queries, exclude in (("train", train_q, False), ("eval", eval_q, True), ("extra", extra_q, True)):
        if not queries:
            continue
        vectors = embed(query_texts(queries, args.words_per_review), "query: ", tokenizer, model,
                        args.max_query_length)
        top_i, top_s = [], []
        for start in range(0, len(queries), 1024):
            scores = (vectors[start:start + 1024] @ items.T).float()
            if exclude:  # products already linked to training reviews cannot be test answers
                scores[:, seen] = -1e4
            s, i = torch.topk(scores, args.k, dim=1)
            top_i.append(i.cpu().numpy().astype(np.int32))
            top_s.append(s.cpu().numpy().astype(np.float32))
        result[f"{label}_idx"] = np.concatenate(top_i)
        result[f"{label}_score"] = np.concatenate(top_s)
        result[f"{label}_qid"] = np.array([q["query_id"] for q in queries])
        if "item_id" in queries[0]:
            gold = np.array([index[q["item_id"]] for q in queries])
            hit = result[f"{label}_idx"] == gold[:, None]
            print(f"{label}: R@10={hit[:, :10].any(1).mean():.5f} R@50={hit[:, :50].any(1).mean():.5f} "
                  f"R@{args.k}={hit.any(1).mean():.5f}", flush=True)
    np.savez(work_path(args, f"{args.name}_ret.npz"), **result)


def mine(args):
    catalog, train, test = load_data(args.data_dir)
    train_q, _, _ = split_queries(train, test, args.split)
    index = {item["item_id"]: n for n, item in enumerate(catalog)}
    data = np.load(work_path(args, f"{args.name}_ret.npz"))
    mined = {}
    for q, row in zip(train_q, data["train_idx"]):
        mined[q["query_id"]] = [int(i) for i in row if i != index[q["item_id"]]][:args.neg_depth]
    work_path(args, f"{args.name}_neg.json").write_text(json.dumps(mined))
    print(f"Mined negatives for {len(mined):,} queries", flush=True)


# ----------------------------------------------------------------------------- cross-encoder

def pair_tokens(tokenizer, queries, passages, args):
    return tokenizer(queries, passages, max_length=args.max_pair_length, truncation="longest_first",
                     padding=True, return_tensors="pt").to("cuda")


def train_cross(args):
    dr.seed_everything(args.seed)
    catalog, train, test = load_data(args.data_dir)
    train_q, _, _ = split_queries(train, test, args.split)
    index = {item["item_id"]: n for n, item in enumerate(catalog)}
    passages = [dr.product_passage(item) for item in catalog]
    queries = query_texts(train_q, args.ce_words_per_review)
    mined = json.loads(work_path(args, f"{args.name}_neg.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, cache_dir=str(args.cache_dir))
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, cache_dir=str(args.cache_dir), num_labels=1).cuda()
    model.gradient_checkpointing_enable()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.ce_learning_rate, weight_decay=0.01)
    group = args.ce_group
    total = len(queries) // args.ce_batch * args.ce_epochs
    warmup = max(1, int(0.06 * total))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))
    rng = random.Random(args.seed)
    step, running, started = 0, 0.0, time.time()
    for epoch in range(args.ce_epochs):
        order = list(range(len(queries)))
        rng.shuffle(order)
        for start in range(0, len(order) - args.ce_batch + 1, args.ce_batch):
            q_text, p_text = [], []
            for i in order[start:start + args.ce_batch]:
                negs = rng.sample(mined[train_q[i]["query_id"]][:args.ce_neg_depth], group - 1)
                for item in [index[train_q[i]["item_id"]], *negs]:
                    q_text.append(queries[i])
                    p_text.append(passages[item])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**pair_tokens(tokenizer, q_text, p_text, args)).logits.float()
            logits = logits.view(-1, group)
            loss = F.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device="cuda"))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            running += loss.item()
            if step % 100 == 0:
                print(f"cross epoch {epoch + 1} step {step}/{total} loss {running / 100:.4f} "
                      f"{time.time() - started:.0f}s", flush=True)
                running = 0.0
    out = work_path(args, f"{args.name}_cross")
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print(f"Saved cross-encoder to {out}", flush=True)


def rerank(args):
    catalog, train, test = load_data(args.data_dir)
    _, eval_q, _ = split_queries(train, test, args.split)
    passages = [dr.product_passage(item) for item in catalog]
    queries = query_texts(eval_q, args.ce_words_per_review)
    path = work_path(args, f"{args.name}_cross")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).cuda().eval()
    cand = np.load(work_path(args, f"{args.name}_ret.npz"))["eval_idx"][:, :args.rerank_k]
    scores = np.zeros(cand.shape, dtype=np.float32)
    pairs = [(q, j) for q in range(len(queries)) for j in range(args.rerank_k)]
    started = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(pairs), args.ce_infer_batch):
            chunk = pairs[start:start + args.ce_infer_batch]
            tokens = pair_tokens(tokenizer, [queries[q] for q, _ in chunk],
                                 [passages[cand[q, j]] for q, j in chunk], args)
            values = model(**tokens).logits.float().squeeze(-1).cpu().numpy()
            for (q, j), v in zip(chunk, values):
                scores[q, j] = v
            if (start // args.ce_infer_batch) % 500 == 0:
                print(f"rerank {start:,}/{len(pairs):,} {time.time() - started:.0f}s", flush=True)
    np.save(work_path(args, f"{args.name}_ce.npy"), scores)


# ----------------------------------------------------------------------------- final ranking

def column_normalise(idx_blocks, score_blocks, temperature: float):
    """Log-softmax of each product's scores over all queries that retrieved it.

    A product that is the best match for another review set is less likely to be this one,
    which uses the structure that every evaluation instance describes a different product.
    """
    idx = np.concatenate(idx_blocks)
    s = np.concatenate(score_blocks).astype(np.float64) / temperature
    flat_i, flat_s = idx.ravel(), s.ravel()
    col_max = np.full(idx.max() + 1, -np.inf)
    np.maximum.at(col_max, flat_i, flat_s)
    col_sum = np.zeros(idx.max() + 1)
    np.add.at(col_sum, flat_i, np.exp(flat_s - col_max[flat_i]))
    log_col = flat_s - col_max[flat_i] - np.log(col_sum[flat_i])
    out, offset = [], 0
    for block in idx_blocks:
        n = block.size
        out.append(log_col[offset:offset + n].reshape(block.shape))
        offset += n
    return out


def final(args):
    catalog, train, test = load_data(args.data_dir)
    _, eval_q, _ = split_queries(train, test, args.split)
    data = np.load(work_path(args, f"{args.name}_ret.npz"))
    idx, score = data["eval_idx"], data["eval_score"]
    blocks_i, blocks_s = [idx], [score]
    if "extra_idx" in data:  # validation: normalise jointly with test queries, as at submission time
        blocks_i.append(data["extra_idx"])
        blocks_s.append(data["extra_score"])
    k = args.rerank_k
    ce_path = work_path(args, f"{args.name}_ce.npy")
    ce = np.load(ce_path) if ce_path.exists() and args.ce_weight > 0 else None
    index = {item["item_id"]: n for n, item in enumerate(catalog)}
    gold = np.array([index[q["item_id"]] for q in eval_q]) if "item_id" in eval_q[0] else None

    def evaluate(rank_idx):
        return float((rank_idx[:, :10] == gold[:, None]).any(1).mean())

    combos = []
    for tau in args.col_temperatures:
        col = column_normalise(blocks_i, blocks_s, tau)[0] if tau > 0 else np.zeros_like(score)
        for w in args.col_weights:
            base = score / args.row_temperature + w * col
            final_score = base[:, :k].copy()
            if ce is not None:
                final_score += args.ce_weight * ce
            order = np.argsort(-final_score, axis=1, kind="stable")
            ranked = np.take_along_axis(idx[:, :k], order, axis=1)
            combos.append((tau, w, ranked))
            if gold is not None:
                print(f"col_tau={tau} col_w={w} ce_w={args.ce_weight if ce is not None else 0} "
                      f"R@10={evaluate(ranked):.5f}", flush=True)
    if gold is not None:
        print(f"bi-encoder only R@10={evaluate(idx):.5f}", flush=True)
        return
    tau, w, ranked = combos[0]
    item_ids = [item["item_id"] for item in catalog]
    dr.write_submission(eval_q, [[item_ids[i] for i in row[:10]] for row in ranked], args.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("encoder", "retrieve", "mine", "cross", "rerank", "final"))
    p.add_argument("--split", choices=("val", "full"), default="val")
    p.add_argument("--name", default="enc")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--work-dir", type=Path, default=Path("/home/ec2-user/SageMaker/work"))
    p.add_argument("--cache-dir", type=Path, default=Path("/home/ec2-user/SageMaker/hf"))
    p.add_argument("--output", type=Path, default=Path("outputs/2025320513_final.csv"))
    p.add_argument("--seed", type=int, default=dr.SEED)
    p.add_argument("--negatives", default=None)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--temperature", type=float, default=0.02)
    p.add_argument("--neg-skip", type=int, default=2)
    p.add_argument("--neg-depth", type=int, default=50)
    p.add_argument("--words-per-review", type=int, default=80)
    p.add_argument("--max-query-length", type=int, default=512)
    p.add_argument("--max-product-length", type=int, default=384)
    p.add_argument("--k", type=int, default=200)
    p.add_argument("--ce-words-per-review", type=int, default=60)
    p.add_argument("--max-pair-length", type=int, default=512)
    p.add_argument("--ce-group", type=int, default=8)
    p.add_argument("--ce-batch", type=int, default=4)
    p.add_argument("--ce-epochs", type=int, default=1)
    p.add_argument("--ce-learning-rate", type=float, default=2e-5)
    p.add_argument("--ce-neg-depth", type=int, default=30)
    p.add_argument("--ce-infer-batch", type=int, default=128)
    p.add_argument("--rerank-k", type=int, default=30)
    p.add_argument("--row-temperature", type=float, default=0.02)
    p.add_argument("--col-temperatures", type=float, nargs="+", default=[0.02])
    p.add_argument("--col-weights", type=float, nargs="+", default=[1.0])
    p.add_argument("--ce-weight", type=float, default=0.0)
    args = p.parse_args()
    dr.seed_everything(args.seed)
    {"encoder": train_encoder, "retrieve": retrieve, "mine": mine, "cross": train_cross,
     "rerank": rerank, "final": final}[args.stage](args)


if __name__ == "__main__":
    main()
