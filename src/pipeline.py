"""Final retrieval pipeline for the DATA304 project (GPU required).

Stages (each writes its result under --work-dir so later stages can be re-run alone):
  encoder   fine-tune E5 (v1) as a dual encoder (in-batch + mined hard negatives)
  retrieve  encode catalog and queries; save top-K candidates and cosine scores
  mine      turn retrieved training candidates into hard-negative lists
  cross     fine-tune a cross-encoder reranker with a listwise loss on hard negatives
  rerank    score evaluation candidates with the cross-encoder
  final     combine scores (optionally excluding products linked to training reviews),
            normalise scores across queries, then evaluate or write the Kaggle CSV

--split val  : encoder/reranker see 16,000 training queries; the seed-42 4,000 are held out.
--split full : all 20,000 training queries are used; evaluation queries are the test set.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

import dense_retrieval as dr

MODEL_NAME = dr.MODEL_NAME
AMP_DTYPE = torch.bfloat16  # --amp fp16 for GPUs without bfloat16 (e.g. Kaggle T4); adds loss scaling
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

def load_bi_encoder(path: str | Path | None, cache_dir: Path | None):
    source = str(path) if path else MODEL_NAME
    kwargs = {} if path else {"revision": MODEL_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, cache_dir=cache_dir and str(cache_dir), **kwargs)
    model = AutoModel.from_pretrained(source, cache_dir=cache_dir and str(cache_dir), **kwargs).cuda()
    return tokenizer, model


def embed(texts, prefix, tokenizer, model, max_length, batch_size=256):
    model.eval()
    order = np.argsort([-len(t) for t in texts])  # length bucketing for speed
    out = torch.empty((len(texts), model.config.hidden_size), dtype=torch.float16, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=AMP_DTYPE):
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
    instances = list(train_q)
    negatives = None
    if args.negatives:
        mined = json.loads(Path(args.negatives).read_text())
        negatives = [mined[q["query_id"]] for q in train_q]
    if args.pseudo:  # self-training: confident matches of unlabeled review sets (labels predicted, not given)
        labels = json.loads(Path(args.pseudo).read_text())
        _, eval_q, extra_q = split_queries(train, test, args.split)
        added = [q for q in [*eval_q, *extra_q] if q["query_id"] in labels]
        queries += query_texts(added, args.words_per_review)
        gold += [labels[q["query_id"]] for q in added]
        instances += added
        if negatives is not None:
            negatives += [[] for _ in added]
        print(f"Training pairs: {len(train_q):,} labeled + {len(added):,} pseudo-labeled", flush=True)

    tokenizer, model = load_bi_encoder(None, args.cache_dir)
    model.gradient_checkpointing_enable()
    model.train()
    # --data-parallel: split each batch over all visible GPUs (e.g. Kaggle T4 x2); same loss
    fwd = torch.nn.DataParallel(model) if args.data_parallel and torch.cuda.device_count() > 1 else model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP_DTYPE == torch.float16)
    steps_per_epoch = len(queries) // args.batch_size
    total = steps_per_epoch * args.epochs
    warmup = max(1, int(0.06 * total))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))
    rng = random.Random(args.seed)
    step, started = 0, time.time()
    ckpt_path = work_path(args, f"{args.name}_ckpt.pt")
    resume = torch.load(ckpt_path, weights_only=False) if args.ckpt_every and ckpt_path.exists() else None
    if resume:  # continue an interrupted run from its last checkpoint with the same data order
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        if "scaler" in resume:
            scaler.load_state_dict(resume["scaler"])
        torch.set_rng_state(resume["torch_rng"])
        torch.cuda.set_rng_state(resume["cuda_rng"])
        step = resume["step"]
        print(f"Resumed from step {step}", flush=True)
    for epoch in range(args.epochs):
        if resume and epoch < resume["epoch"]:
            continue
        if resume and epoch == resume["epoch"]:
            order, first = resume["order"], resume["start"]
            rng.setstate(resume["py_rng"])
        else:
            order, first = list(range(len(queries))), 0
            rng.shuffle(order)
        running = 0.0
        for start in range(first, steps_per_epoch * args.batch_size, args.batch_size):
            batch = order[start:start + args.batch_size]
            items = [gold[i] for i in batch]
            if negatives is not None:
                taken = set(items)
                for i in batch:  # one hard negative per query, never another query's positive
                    pool = [n for n in negatives[i][args.neg_skip:args.neg_depth] if n not in taken]
                    choice = rng.choice(pool) if pool else rng.randrange(len(passages))
                    taken.add(choice)
                    items.append(choice)
            with torch.autocast("cuda", dtype=AMP_DTYPE):
                q_tok = tokenizer(["query: " + queries[i] for i in batch], max_length=args.max_query_length,
                                  padding=True, truncation=True, return_tensors="pt").to("cuda")
                p_tok = tokenizer(["passage: " + passages[i] for i in items], max_length=args.max_product_length,
                                  padding=True, truncation=True, return_tensors="pt").to("cuda")
                q = dr.pooled_embeddings(fwd, q_tok)
                p = dr.pooled_embeddings(fwd, p_tok)
            if scaler.is_enabled():  # fp16: similarities and losses in fp32
                q, p = q.float(), p.float()
            logits = q @ p.T / args.temperature
            labels = torch.arange(len(batch), device="cuda")
            loss = F.cross_entropy(logits, labels)
            # symmetric term: each positive product should also pick its own review set
            loss = loss + 0.5 * F.cross_entropy(logits[:, :len(batch)].T, labels)
            if args.pair_weight > 0:
                # review-set to review-set term: two disjoint review subsets of one product should match,
                # which teaches the encoder to compare new reviews with labeled training reviews
                halves = ([], [])
                for i in batch:
                    reviews = list(instances[i]["reviews"])
                    rng.shuffle(reviews)
                    halves[0].append(dr.review_query({"reviews": reviews[:3]}, args.words_per_review))
                    halves[1].append(dr.review_query({"reviews": reviews[3:]}, args.words_per_review))
                with torch.autocast("cuda", dtype=AMP_DTYPE):
                    a, b = (dr.pooled_embeddings(fwd, tokenizer(["query: " + t for t in half],
                            max_length=args.max_query_length, padding=True, truncation=True,
                            return_tensors="pt").to("cuda")) for half in halves)
                if scaler.is_enabled():
                    a, b = a.float(), b.float()
                pair_logits = a @ b.T / args.temperature
                loss = loss + args.pair_weight * 0.5 * (F.cross_entropy(pair_logits, labels)
                                                        + F.cross_entropy(pair_logits.T, labels))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            running += loss.item()
            if step % 100 == 0:
                print(f"epoch {epoch + 1} step {step}/{total} loss {running / 100:.4f} "
                      f"{time.time() - started:.0f}s", flush=True)
                running = 0.0
            if args.ckpt_every and step % args.ckpt_every == 0 and step < total:
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state(), "py_rng": rng.getstate(),
                            "step": step, "epoch": epoch, "order": order,
                            "start": start + args.batch_size}, str(ckpt_path) + ".tmp")
                os.replace(str(ckpt_path) + ".tmp", ckpt_path)
    out = work_path(args, args.name)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print(f"Saved encoder to {out}", flush=True)
    if ckpt_path.exists():
        ckpt_path.unlink()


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
            if exclude and args.exclude_seen:  # off by default: Kaggle showed test answers overlap training products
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


def subset_query(instance, start, end, words_per_review):
    return dr.review_query({"reviews": instance["reviews"][start:end]}, words_per_review)


def mean_year(reviews):
    """Mean review time in years. Reviews of one product cluster in time (median within-set
    std 0.6 years versus 3.1 years across products), so time separates look-alike products."""
    return float(np.mean([r["timestamp"] for r in reviews])) / 1000 / 86400 / 365.25


def twin(args):
    """Review-to-review matching: a product's score also uses the similarity between the
    evaluation reviews and the labeled training reviews of that product.

    val : the validation split has no product overlap with training, so overlap is simulated.
          Half of the validation instances are split into a 3-review query and a 2-review
          "twin" that joins the labeled index; the other half have no twin.
    full: index = all 20,000 training review sets; queries = test review sets.
    """
    catalog, train, test = load_data(args.data_dir)
    train_q, eval_q, _ = split_queries(train, test, args.split)
    index = {item["item_id"]: n for n, item in enumerate(catalog)}
    tokenizer, model = load_bi_encoder(work_path(args, args.name), args.cache_dir)
    P = embed([dr.product_passage(item) for item in catalog], "passage: ", tokenizer, model,
              args.max_product_length)
    labeled_text = query_texts(train_q, args.words_per_review)
    labeled_item = [index[q["item_id"]] for q in train_q]
    if args.twin_test:  # apply a validation-mode encoder to the test set: index every labeled review set
        eval_q = test
        labeled_text = query_texts(train, args.words_per_review)
        labeled_item = [index[q["item_id"]] for q in train]
        twinned = set()
        q_text = query_texts(eval_q, args.words_per_review)
        q_year = [mean_year(q["reviews"]) for q in eval_q]
        t_year = [mean_year(q["reviews"]) for q in train]
    elif args.split == "val":
        twinned = set(random.Random(args.seed).sample(range(len(eval_q)), len(eval_q) // 2))
        q_text = [subset_query(q, 0, 3, args.words_per_review) for q in eval_q]
        q_year = [mean_year(q["reviews"][:3]) for q in eval_q]
        t_year = [mean_year(q["reviews"]) for q in train_q]
        for n in sorted(twinned):
            labeled_text.append(subset_query(eval_q[n], 3, 5, args.words_per_review))
            labeled_item.append(index[eval_q[n]["item_id"]])
            t_year.append(mean_year(eval_q[n]["reviews"][3:5]))
    else:
        twinned = set()
        q_text = query_texts(eval_q, args.words_per_review)
        q_year = [mean_year(q["reviews"]) for q in eval_q]
        t_year = [mean_year(q["reviews"]) for q in train_q]
    Q = embed(q_text, "query: ", tokenizer, model, args.max_query_length)
    T = embed(labeled_text, "query: ", tokenizer, model, args.max_query_length)
    item_of_t = torch.as_tensor(labeled_item, device="cuda")
    QY = torch.as_tensor(q_year, device="cuda", dtype=torch.float32)
    TY = torch.as_tensor(t_year, device="cuda", dtype=torch.float32)
    gold = (torch.as_tensor([index[q["item_id"]] for q in eval_q], device="cuda")
            if "item_id" in eval_q[0] else None)
    mask = torch.as_tensor([n in twinned for n in range(len(eval_q))], device="cuda")

    def scored(beta, temp, gamma, null, start, end):
        s = (Q[start:end] @ P.T).float()
        # relative evidence: how strongly one labeled review set stands out among all of them,
        # discounted by the gap in review time; a "no twin" option (logit `null`) absorbs the
        # mass when no labeled review set matches well
        logits = (Q[start:end] @ T.T).float() / temp
        if gamma > 0:
            logits -= gamma * (QY[start:end, None] - TY[None, :]).abs()
        if null is not None:
            logits = torch.cat([logits, torch.full_like(logits[:, :1], null / temp)], dim=1)
        tw = torch.softmax(logits, dim=1)[:, :T.shape[0]] * beta
        s.index_add_(1, item_of_t, tw)  # each product has at most one labeled review set here
        return s

    nulls = [None if v < 0 else v for v in args.twin_nulls]
    if args.twin_dump:  # raw similarities for tuning metadata features on the CPU
        tw_i, tw_c, p_i, p_s = [], [], [], []
        for start in range(0, len(eval_q), 1024):
            c, i = torch.topk((Q[start:start + 1024] @ T.T).float(), 512, dim=1)
            tw_i.append(i.cpu().numpy().astype(np.int32)); tw_c.append(c.cpu().numpy())
            s, i = torch.topk((Q[start:start + 1024] @ P.T).float(), args.k, dim=1)
            p_i.append(i.cpu().numpy().astype(np.int32)); p_s.append(s.cpu().numpy())
        np.savez(args.twin_dump, tw_idx=np.concatenate(tw_i), tw_cos=np.concatenate(tw_c),
                 p_idx=np.concatenate(p_i), p_score=np.concatenate(p_s), item_of_t=np.array(labeled_item),
                 gold=(gold.cpu().numpy() if gold is not None else np.full(len(eval_q), -1)),
                 mask=mask.cpu().numpy(), qid=np.array([q["query_id"] for q in eval_q]))
        print(f"Dumped twin similarities to {args.twin_dump}", flush=True)
        return
    grid = [(b, m, g, z) for b in args.twin_betas for m in args.twin_temps
            for g in args.twin_gammas for z in nulls]
    if gold is not None:
        for beta, temp, gamma, null in grid:
            hits = []
            for start in range(0, len(eval_q), 1024):
                top = torch.topk(scored(beta, temp, gamma, null, start, start + 1024), 10, dim=1).indices
                hits.append((top == gold[start:start + 1024, None]).any(1))
            hits = torch.cat(hits)
            print(f"twin beta={beta} temp={temp} gamma={gamma} null={null} R@10 all={hits.float().mean():.5f} "
                  f"with-twin={hits[mask].float().mean():.5f} no-twin={hits[~mask].float().mean():.5f}",
                  flush=True)
        return
    for n, (beta, temp, gamma, null) in enumerate(grid):  # one file per setting; the first keeps the plain name
        top_i, top_s = [], []
        for start in range(0, len(eval_q), 1024):
            s, i = torch.topk(scored(beta, temp, gamma, null, start, start + 1024), args.k, dim=1)
            top_i.append(i.cpu().numpy().astype(np.int32))
            top_s.append(s.cpu().numpy().astype(np.float32))
        tag = "tw" if n == 0 else f"tw_b{beta}_t{temp}_g{gamma}_n{null}"
        out = (args.work_dir / "full" / f"{args.name}{tag}_ret.npz") if args.twin_test else work_path(args, f"{args.name}_{tag}_ret.npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, eval_idx=np.concatenate(top_i),
                 eval_score=np.concatenate(top_s), eval_qid=np.array([q["query_id"] for q in eval_q]))
        print(f"Saved twin-augmented candidates to {out} (beta={beta}, temp={temp}, gamma={gamma}, null={null})", flush=True)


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


def ce_logits(model, tokens):
    """Mean-pooled token states -> linear score. E5 is trained with mean pooling, so its [CLS]
    state (used by the default BERT classification head) barely varies across inputs."""
    hidden = model.bert(**tokens).last_hidden_state
    mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
    return model.classifier(model.dropout(pooled))


def train_cross(args):
    dr.seed_everything(args.seed)
    catalog, train, test = load_data(args.data_dir)
    train_q, _, _ = split_queries(train, test, args.split)
    index = {item["item_id"]: n for n, item in enumerate(catalog)}
    passages = [dr.product_passage(item) for item in catalog]
    queries = query_texts(train_q, args.ce_words_per_review)
    mined = json.loads(work_path(args, f"{args.name}_neg.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, cache_dir=args.cache_dir and str(args.cache_dir))
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, cache_dir=args.cache_dir and str(args.cache_dir), num_labels=1).cuda()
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
            with torch.autocast("cuda", dtype=AMP_DTYPE):
                logits = ce_logits(model, pair_tokens(tokenizer, q_text, p_text, args)).float()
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
    _, eval_q, extra_q = split_queries(train, test, args.split)
    passages = [dr.product_passage(item) for item in catalog]
    path = work_path(args, f"{args.name}_cross")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).cuda().eval()
    data = np.load(work_path(args, f"{args.name}_ret.npz"))
    blocks = [("eval", eval_q, "_ce.npy")]
    if extra_q:  # validation: also score test queries so joint normalisation matches submission
        blocks.append(("extra", extra_q, "_ce_extra.npy"))
    for label, block_q, suffix in blocks:
        cand = data[f"{label}_idx"][:, :args.rerank_k]
        scores = cross_scores(tokenizer, model, query_texts(block_q, args.ce_words_per_review),
                              passages, cand, args)
        np.save(work_path(args, f"{args.name}{suffix}"), scores)


def cross_scores(tokenizer, model, queries, passages, cand, args):
    scores = np.zeros(cand.shape, dtype=np.float32)
    pairs = [(q, j) for q in range(len(queries)) for j in range(args.rerank_k)]
    started = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=AMP_DTYPE):
        for start in range(0, len(pairs), args.ce_infer_batch):
            chunk = pairs[start:start + args.ce_infer_batch]
            tokens = pair_tokens(tokenizer, [queries[q] for q, _ in chunk],
                                 [passages[cand[q, j]] for q, j in chunk], args)
            values = ce_logits(model, tokens).float().squeeze(-1).cpu().numpy()
            for (q, j), v in zip(chunk, values):
                scores[q, j] = v
            if (start // args.ce_infer_batch) % 500 == 0:
                print(f"rerank {start:,}/{len(pairs):,} {time.time() - started:.0f}s", flush=True)
    return scores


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


def log_softmax_rows(x):
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def combined_scores(args, tau, w):
    """Dual-softmax log-probabilities for every query block (eval first, then extra)."""
    data = np.load(work_path(args, f"{args.name}_ret.npz"))
    k = args.rerank_k
    blocks_i = [data["eval_idx"][:, :k]]
    blocks_s = [data["eval_score"][:, :k].astype(np.float64)]
    if "extra_idx" in data:  # validation: normalise jointly with test queries, as at submission time
        blocks_i.append(data["extra_idx"][:, :k])
        blocks_s.append(data["extra_score"][:, :k].astype(np.float64))
    ce_path = work_path(args, f"{args.name}_ce.npy")
    if args.ce_weight > 0 and ce_path.exists():
        blocks_s[0] = blocks_s[0] + args.ce_weight * args.row_temperature * np.load(ce_path)[:, :k]
        extra_ce = work_path(args, f"{args.name}_ce_extra.npy")
        if len(blocks_s) > 1 and extra_ce.exists():
            blocks_s[1] = blocks_s[1] + args.ce_weight * args.row_temperature * np.load(extra_ce)[:, :k]
    cols = column_normalise(blocks_i, blocks_s, tau) if tau > 0 else [np.zeros_like(s) for s in blocks_s]
    scores = [log_softmax_rows(s / args.row_temperature) + w * c for s, c in zip(blocks_s, cols)]
    return blocks_i, scores


def greedy_assign(blocks_i, scores, penalty):
    """One-to-one matching heuristic: confident (query, product) pairs claim the product;
    the product is then pushed down for every other query by `penalty` (log-prob units)."""
    idx = np.concatenate(blocks_i)
    s = np.concatenate(scores)
    best = idx[np.arange(len(idx)), s.argmax(axis=1)]
    owner = np.full(idx.max() + 1, -1)
    for q in np.argsort(-s.max(axis=1), kind="stable"):
        if owner[best[q]] < 0:
            owner[best[q]] = q
    claimed = owner[idx]
    adjusted = s - penalty * ((claimed >= 0) & (claimed != np.arange(len(idx))[:, None]))
    out, offset = [], 0
    for block in blocks_i:
        out.append(adjusted[offset:offset + len(block)])
        offset += len(block)
    return out


def rank(blocks_i, scores):
    order = np.argsort(-scores[0], axis=1, kind="stable")
    return np.take_along_axis(blocks_i[0], order, axis=1)


def final(args):
    catalog, train, test = load_data(args.data_dir)
    _, eval_q, _ = split_queries(train, test, args.split)
    index = {item["item_id"]: n for n, item in enumerate(catalog)}
    gold = np.array([index[q["item_id"]] for q in eval_q]) if "item_id" in eval_q[0] else None

    def evaluate(rank_idx):
        return float((rank_idx[:, :10] == gold[:, None]).any(1).mean())

    chosen = chosen_extra = None
    for tau in args.col_temperatures:
        for w in args.col_weights:
            blocks_i, scores = combined_scores(args, tau, w)
            for penalty in args.assign_penalties:
                adjusted = greedy_assign(blocks_i, scores, penalty) if penalty > 0 else scores
                ranked = rank(blocks_i, adjusted)
                chosen = chosen if chosen is not None else ranked
                if args.submit_extra and len(blocks_i) > 1 and chosen_extra is None:
                    # validation-mode models also scored the test queries; write them as a submission
                    chosen_extra = np.take_along_axis(blocks_i[1], np.argsort(-adjusted[1], axis=1, kind="stable"), axis=1)
                if gold is not None:
                    print(f"col_tau={tau} col_w={w} assign_penalty={penalty} ce_w={args.ce_weight} "
                          f"R@1={float((ranked[:, 0] == gold).mean()):.5f} R@10={evaluate(ranked):.5f}",
                          flush=True)
    item_ids = [item["item_id"] for item in catalog]
    if chosen_extra is not None:
        dr.write_submission(test, [[item_ids[i] for i in row[:10]] for row in chosen_extra], args.submit_extra)
    if gold is not None:
        return
    dr.write_submission(eval_q, [[item_ids[i] for i in row[:10]] for row in chosen], args.output)


def pseudo(args):
    """Self-training labels: unlabeled queries whose best product is confident and unclaimed."""
    catalog, train, test = load_data(args.data_dir)
    _, eval_q, extra_q = split_queries(train, test, args.split)
    blocks_i, scores = combined_scores(args, args.col_temperatures[0], args.col_weights[0])
    queries = [*eval_q, *extra_q]
    idx, s = np.concatenate(blocks_i), np.concatenate(scores)
    prob = np.exp(log_softmax_rows(s))
    best = prob.argmax(axis=1)
    conf = prob[np.arange(len(prob)), best]
    owner = {}
    for q in np.argsort(-conf, kind="stable"):
        item = int(idx[q, best[q]])
        if conf[q] >= args.pseudo_threshold and item not in owner:
            owner[item] = int(q)
    labels = {queries[q]["query_id"]: item for item, q in owner.items()}
    index = {item["item_id"]: n for n, item in enumerate(catalog)}
    checked = [(index[queries[q]["item_id"]] == item) for item, q in owner.items() if "item_id" in queries[q]]
    if checked:  # validation only: precision on held-out queries, never used for training
        print(f"pseudo-label precision on validation queries: {np.mean(checked):.4f} ({len(checked)})", flush=True)
    work_path(args, f"{args.name}_pseudo.json").write_text(json.dumps(labels))
    print(f"Pseudo-labels: {len(labels):,} of {len(queries):,} unlabeled queries "
          f"(threshold {args.pseudo_threshold})", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("encoder", "retrieve", "mine", "cross", "rerank", "final", "pseudo", "twin"))
    p.add_argument("--split", choices=("val", "full"), default="val")
    p.add_argument("--name", default="enc")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--work-dir", type=Path, default=Path("work"))
    p.add_argument("--cache-dir", type=Path, default=None, help="Hugging Face cache folder (default: the standard Hugging Face cache)")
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
    p.add_argument("--assign-penalties", type=float, nargs="+", default=[0.0])
    p.add_argument("--pseudo", default=None)
    p.add_argument("--pseudo-threshold", type=float, default=0.9)
    p.add_argument("--exclude-seen", action="store_true")
    p.add_argument("--pair-weight", type=float, default=0.0)
    p.add_argument("--submit-extra", type=Path, default=None)
    p.add_argument("--twin-test", action="store_true")
    p.add_argument("--base-model", default=None)
    p.add_argument("--ckpt-every", type=int, default=300)
    p.add_argument("--base-revision", default=None)
    p.add_argument("--amp", choices=("bf16", "fp16"), default="bf16")
    p.add_argument("--data-parallel", action="store_true")
    p.add_argument("--twin-betas", type=float, nargs="+", default=[1.0])
    p.add_argument("--twin-temps", type=float, nargs="+", default=[0.02])
    p.add_argument("--twin-gammas", type=float, nargs="+", default=[0.0],
                   help="penalty per year of gap between mean review times (logit units)")
    p.add_argument("--twin-dump", type=Path, default=None,
                   help="save top twin/product similarities instead of scoring (for CPU tuning)")
    p.add_argument("--twin-nulls", type=float, nargs="+", default=[-1.0],
                   help="cosine level of the 'no twin' option; negative disables it")
    args = p.parse_args()
    global MODEL_NAME, MODEL_REVISION, AMP_DTYPE
    AMP_DTYPE = torch.float16 if args.amp == "fp16" else torch.bfloat16
    if args.base_model:  # e.g. intfloat/e5-large, pinned to a commit for reproducibility
        MODEL_NAME, MODEL_REVISION = args.base_model, args.base_revision
    dr.seed_everything(args.seed)
    {"encoder": train_encoder, "retrieve": retrieve, "mine": mine, "cross": train_cross,
     "rerank": rerank, "final": final, "pseudo": pseudo, "twin": twin}[args.stage](args)


if __name__ == "__main__":
    main()
