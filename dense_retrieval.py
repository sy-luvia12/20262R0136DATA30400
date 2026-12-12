"""E5 dense retrieval experiments for the DATA304 final project (GPU required)."""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from bm25_baseline import BM25Index, product_text as bm25_product_text, query_text as bm25_query_text, tokenize as bm25_tokenize


SEED = 42
TOP_K = 10
# E5 v1 (Wang et al., 2022, arXiv:2212.03533): pre-trained on CCPairs (Reddit, StackExchange, Wikipedia,
# S2ORC, Common Crawl, news) and fine-tuned on MS-MARCO, NQ and NLI, with no Amazon data.
# The v2 checkpoints are not allowed: their training data is not documented.
MODEL_NAME = "intfloat/e5-base"
MODEL_REVISION = "b533fe4636f4a2507c08ddab40644d20b0006d6a"
WORD_RE = re.compile(r"\S+")
HTML_TAG_RE = re.compile(r"<[^>]+>")
VIDEO_RE = re.compile(r"\[\[VIDEOID:[^\]]+\]\]", flags=re.IGNORECASE)


def load_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def clean_review(text: str) -> str:
    text = html.unescape(text or "")
    text = HTML_TAG_RE.sub(" ", text)
    text = VIDEO_RE.sub(" ", text)
    return " ".join(text.split())


def review_query(instance: dict, words_per_review: int = 80) -> str:
    """Keep a short portion of every review so early reviews do not crowd out later ones."""
    snippets = []
    for review in instance.get("reviews", []):
        words = WORD_RE.findall(clean_review(review.get("text", "")))
        snippets.append(" ".join(words[:words_per_review]))
    return " ".join(snippets)


def product_passage(item: dict) -> str:
    return " ".join(
        f"{label}: {item.get(key) or ''}"
        for label, key in (
            ("Title", "title"),
            ("Store", "store"),
            ("Features", "features"),
            ("Description", "description"),
        )
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_encoder(cache_dir: Path):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required. Run this script on the SageMaker L4 notebook.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, cache_dir=str(cache_dir), trust_remote_code=False
    )
    model = AutoModel.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, cache_dir=str(cache_dir), trust_remote_code=False
    )
    device = torch.device("cuda")
    model.to(device)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)}; mixed precision: {amp_dtype}", flush=True)
    print(f"Encoder: {MODEL_NAME}@{MODEL_REVISION}", flush=True)
    return tokenizer, model, device, amp_dtype


def pooled_embeddings(model, token_batch: dict[str, torch.Tensor]) -> torch.Tensor:
    outputs = model(**token_batch)
    mask = token_batch["attention_mask"].unsqueeze(-1).to(outputs.last_hidden_state.dtype)
    pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    return F.normalize(pooled.float(), p=2, dim=1)


def encode_texts(
    texts: list[str],
    prefix: str,
    tokenizer,
    model,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_length: int,
    batch_size: int,
    with_grad: bool = False,
) -> torch.Tensor:
    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = [prefix + text for text in texts[start : start + batch_size]]
        tokens = tokenizer(
            batch,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        tokens = {key: value.to(device) for key, value in tokens.items()}
        grad = torch.enable_grad() if with_grad else torch.inference_mode()
        with grad:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                embeddings = pooled_embeddings(model, tokens)
        chunks.append(embeddings)
    if not chunks:
        return torch.empty((0, model.config.hidden_size), dtype=torch.float32, device=device)
    return torch.cat(chunks, dim=0)


def embed_catalog(catalog: list[dict], tokenizer, model, device, amp_dtype, args):
    model.eval()
    texts = [product_passage(item) for item in catalog]
    embeddings = encode_texts(
        texts, "passage: ", tokenizer, model, device, amp_dtype,
        args.max_product_length, args.inference_batch_size,
    )
    return embeddings


def ranked_predictions(
    queries: list[dict], item_ids: list[str], product_vectors: torch.Tensor,
    tokenizer, model, device, amp_dtype, args,
) -> list[list[str]]:
    model.eval()
    query_texts = [review_query(query, args.words_per_review) for query in queries]
    all_predictions: list[list[str]] = []
    for start in range(0, len(queries), args.inference_batch_size):
        vectors = encode_texts(
            query_texts[start : start + args.inference_batch_size],
            "query: ", tokenizer, model, device, amp_dtype,
            args.max_query_length, args.inference_batch_size,
        )
        scores = vectors @ product_vectors.T
        top_indices = torch.topk(scores, k=TOP_K, dim=1).indices.cpu().tolist()
        all_predictions.extend([[item_ids[i] for i in row] for row in top_indices])
    return all_predictions


def ranked_review_mean_predictions(
    queries: list[dict], item_ids: list[str], product_vectors: torch.Tensor,
    tokenizer, model, device, amp_dtype, args,
) -> list[list[str]]:
    """Encode reviews independently and average normalized review vectors."""
    model.eval()
    review_groups = [
        [" ".join(WORD_RE.findall(clean_review(review.get("text", "")))[:args.words_per_review])
         for review in query.get("reviews", [])]
        for query in queries
    ]
    flattened = [review for group in review_groups for review in group]
    vectors = encode_texts(
        flattened, "query: ", tokenizer, model, device, amp_dtype,
        args.max_query_length, args.inference_batch_size,
    )
    offsets = np.cumsum([0, *[len(group) for group in review_groups]])
    query_vectors = []
    for start, end in zip(offsets[:-1], offsets[1:]):
        if start == end:
            query_vectors.append(torch.zeros(product_vectors.shape[1], device=device))
        else:
            query_vectors.append(F.normalize(vectors[start:end].mean(dim=0), p=2, dim=0))
    query_vectors = torch.stack(query_vectors)
    scores = query_vectors @ product_vectors.T
    top_indices = torch.topk(scores, k=TOP_K, dim=1).indices.cpu().tolist()
    return [[item_ids[i] for i in row] for row in top_indices]


def ranked_dense_candidates(
    queries: list[dict], item_ids: list[str], product_vectors: torch.Tensor,
    tokenizer, model, device, amp_dtype, args, candidate_k: int,
) -> list[list[str]]:
    """Return dense rankings wider than Top-10 for candidate fusion."""
    model.eval()
    query_texts = [review_query(query, args.words_per_review) for query in queries]
    rankings: list[list[str]] = []
    for start in range(0, len(queries), args.inference_batch_size):
        vectors = encode_texts(
            query_texts[start : start + args.inference_batch_size],
            "query: ", tokenizer, model, device, amp_dtype,
            args.max_query_length, args.inference_batch_size,
        )
        scores = vectors @ product_vectors.T
        top_indices = torch.topk(scores, k=candidate_k, dim=1).indices.cpu().tolist()
        rankings.extend([[item_ids[i] for i in row] for row in top_indices])
    return rankings


def dense_candidates_with_scores(
    queries, item_ids, product_vectors, tokenizer, model, device, amp_dtype, args,
):
    """Return top candidates and their actual cosine similarities."""
    model.eval()
    texts = [review_query(query, args.words_per_review) for query in queries]
    rankings, similarities = [], []
    for start in range(0, len(queries), args.inference_batch_size):
        vectors = encode_texts(
            texts[start:start + args.inference_batch_size], "query: ", tokenizer, model,
            device, amp_dtype, args.max_query_length, args.inference_batch_size,
        )
        values, indices = torch.topk(vectors @ product_vectors.T, k=args.candidate_k, dim=1)
        rankings.extend([[item_ids[i] for i in row] for row in indices.cpu().tolist()])
        similarities.extend(values.cpu().tolist())
    return rankings, similarities


def stage2_features(queries, dense_ranked, similarities, lexical_ranked, catalog_by_id):
    """Use dense scores, both ranks, and title/store term overlap."""
    candidate_rows, feature_rows = [], []
    for query, dense_row, score_row, lexical_row in zip(
        queries, dense_ranked, similarities, lexical_ranked
    ):
        dense_info = {item_id: (rank, score) for rank, (item_id, score) in
                      enumerate(zip(dense_row, score_row), 1)}
        lexical_ranks = {item_id: rank for rank, item_id in enumerate(lexical_row, 1)}
        candidates = list(dict.fromkeys([*dense_row, *lexical_row]))
        query_terms = set(bm25_tokenize(bm25_query_text(query)))
        features = np.zeros((len(candidates), 5), dtype=np.float32)
        for index, item_id in enumerate(candidates):
            if item_id in dense_info:
                rank, score = dense_info[item_id]
                features[index, 0] = score
                features[index, 1] = 1 / rank
            if item_id in lexical_ranks:
                features[index, 2] = 1 / lexical_ranks[item_id]
            item = catalog_by_id[item_id]
            for column, field in ((3, "title"), (4, "store")):
                terms = set(bm25_tokenize(item.get(field) or ""))
                features[index, column] = len(query_terms & terms) / max(1, len(terms))
        candidate_rows.append(candidates)
        feature_rows.append(features)
    return candidate_rows, feature_rows


def reciprocal_rank_fusion(dense_ranked, lexical_ranked, rrf_k: int) -> list[list[str]]:
    """Fuse independent dense and BM25 candidate lists without score-scale tuning."""
    fused = []
    for dense_row, lexical_row in zip(dense_ranked, lexical_ranked):
        scores: dict[str, float] = {}
        for rank, item_id in enumerate(dense_row, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (rrf_k + rank)
        for rank, item_id in enumerate(lexical_row, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (rrf_k + rank)
        fused.append(sorted(scores, key=lambda item_id: (-scores[item_id], item_id))[:TOP_K])
    return fused


def rank_features(dense_ranked, lexical_ranked):
    """Create candidate IDs and reciprocal-rank feature rows for a query batch."""
    candidate_rows = []
    feature_rows = []
    for dense_row, lexical_row in zip(dense_ranked, lexical_ranked):
        dense_ranks = {item_id: rank for rank, item_id in enumerate(dense_row, start=1)}
        lexical_ranks = {item_id: rank for rank, item_id in enumerate(lexical_row, start=1)}
        candidates = list(dict.fromkeys([*dense_row, *lexical_row]))
        features = np.zeros((len(candidates), 2), dtype=np.float32)
        for index, item_id in enumerate(candidates):
            if item_id in dense_ranks:
                features[index, 0] = 1.0 / dense_ranks[item_id]
            if item_id in lexical_ranks:
                features[index, 1] = 1.0 / lexical_ranks[item_id]
        candidate_rows.append(candidates)
        feature_rows.append(features)
    return candidate_rows, feature_rows


def fit_listwise_ranker(candidate_rows, feature_rows, queries, args):
    """Fit a compact listwise softmax ranker on dense/BM25 candidate features."""
    max_candidates = 2 * args.candidate_k
    usable = [
        index for index, (candidates, query) in enumerate(zip(candidate_rows, queries))
        if query["item_id"] in candidates
    ]
    if not usable:
        raise RuntimeError("No training positives were found in the candidate union.")
    feature_count = feature_rows[0].shape[1]
    x_np = np.zeros((len(usable), max_candidates, feature_count), dtype=np.float32)
    mask_np = np.zeros((len(usable), max_candidates), dtype=np.bool_)
    y_np = np.zeros(len(usable), dtype=np.int64)
    for row_index, source_index in enumerate(usable):
        candidates = candidate_rows[source_index]
        features = feature_rows[source_index]
        count = min(len(candidates), max_candidates)
        x_np[row_index, :count] = features[:count]
        mask_np[row_index, :count] = True
        y_np[row_index] = candidates.index(queries[source_index]["item_id"])

    x_all = torch.from_numpy(x_np)
    mask_all = torch.from_numpy(mask_np)
    y_all = torch.from_numpy(y_np)
    weights = torch.nn.Parameter(torch.ones(feature_count, dtype=torch.float32))
    optimizer = torch.optim.AdamW([weights], lr=args.ltr_learning_rate, weight_decay=0.01)
    for epoch in range(args.ltr_epochs):
        order = list(range(len(usable)))
        random.Random(args.seed + epoch).shuffle(order)
        loss_total = 0.0
        batches = 0
        for start in range(0, len(order), args.ltr_batch_size):
            batch = order[start : start + args.ltr_batch_size]
            scores = torch.einsum("bkd,d->bk", x_all[batch], weights)
            scores = scores.masked_fill(~mask_all[batch], -1e4)
            loss = F.cross_entropy(scores, y_all[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_total += float(loss.detach().item())
            batches += 1
        print(
            f"LTR epoch={epoch + 1}/{args.ltr_epochs} "
            f"loss={loss_total / max(1, batches):.4f} "
            f"weights={weights.detach().tolist()} "
            f"candidate coverage={len(usable):,}/{len(queries):,}",
            flush=True,
        )
    return weights.detach().cpu().numpy(), len(usable)


def rank_with_listwise_model(candidate_rows, feature_rows, weights):
    predictions = []
    for candidates, features in zip(candidate_rows, feature_rows):
        scores = features @ weights
        indices = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), candidates[i]))
        predictions.append([candidates[index] for index in indices[:TOP_K]])
    return predictions


def make_split(train: list[dict], fraction: float, seed: int):
    indices = list(range(len(train)))
    random.Random(seed).shuffle(indices)
    n_valid = max(1, int(len(indices) * fraction))
    return indices[n_valid:], indices[:n_valid]


def score_recall(queries: list[dict], predictions: list[list[str]]) -> float:
    hits = sum(query["item_id"] in predicted for query, predicted in zip(queries, predictions))
    return hits / max(1, len(queries))


def validate_dense(catalog, train, tokenizer, model, device, amp_dtype, args):
    _, valid_indices = make_split(train, args.validation_fraction, args.seed)
    valid = [train[index] for index in valid_indices]
    item_ids = [item["item_id"] for item in catalog]
    started = time.time()
    product_vectors = embed_catalog(catalog, tokenizer, model, device, amp_dtype, args)
    predictions = ranked_predictions(
        valid, item_ids, product_vectors, tokenizer, model, device, amp_dtype, args
    )
    recall = score_recall(valid, predictions)
    print(f"Validation Recall@10: {recall:.5f} ({len(valid):,} queries)", flush=True)
    print(f"Validation elapsed: {time.time() - started:.1f}s", flush=True)
    return recall


def validate_review_mean(catalog, train, tokenizer, model, device, amp_dtype, args):
    """Compare fine-tuned retrieval using concatenated vs mean-of-reviews queries."""
    train_indices, valid_indices = make_split(train, args.validation_fraction, args.seed)
    valid = [train[index] for index in valid_indices]
    item_ids = [item["item_id"] for item in catalog]
    print("Fine-tuning E5 on the training split...", flush=True)
    fine_tune(train, tokenizer, model, device, amp_dtype, args, train_indices)
    print("Embedding catalog and encoding validation queries...", flush=True)
    product_vectors = embed_catalog(catalog, tokenizer, model, device, amp_dtype, args)
    concat = ranked_predictions(
        valid, item_ids, product_vectors, tokenizer, model, device, amp_dtype, args
    )
    mean = ranked_review_mean_predictions(
        valid, item_ids, product_vectors, tokenizer, model, device, amp_dtype, args
    )
    concat_recall = score_recall(valid, concat)
    mean_recall = score_recall(valid, mean)
    print(f"Concatenated reviews Recall@10: {concat_recall:.5f}", flush=True)
    print(f"Mean of independent review vectors Recall@10: {mean_recall:.5f}", flush=True)
    return mean_recall


def validate_hybrid(catalog, train, tokenizer, model, device, amp_dtype, args):
    """Fine-tune E5, then fuse its candidates with BM25 using reciprocal ranks."""
    train_indices, valid_indices = make_split(train, args.validation_fraction, args.seed)
    valid = [train[index] for index in valid_indices]
    item_ids = [item["item_id"] for item in catalog]

    print("Fine-tuning E5 on the training split...", flush=True)
    fine_tune(train, tokenizer, model, device, amp_dtype, args, train_indices)
    print("Embedding catalog and generating dense candidates...", flush=True)
    product_vectors = embed_catalog(catalog, tokenizer, model, device, amp_dtype, args)
    dense_ranked = ranked_dense_candidates(
        valid, item_ids, product_vectors, tokenizer, model, device, amp_dtype, args, args.candidate_k
    )

    print("Building BM25 index and generating lexical candidates...", flush=True)
    bm25_index = BM25Index(bm25_product_text(item) for item in catalog)
    lexical_ranked = []
    for position, query in enumerate(valid, start=1):
        lexical_ranked.append(bm25_index.search(bm25_query_text(query), item_ids, k=args.candidate_k))
        if position % 500 == 0:
            print(f"BM25 candidates: {position:,}/{len(valid):,}", flush=True)

    dense_recall = score_recall(valid, [row[:TOP_K] for row in dense_ranked])
    lexical_recall = score_recall(valid, [row[:TOP_K] for row in lexical_ranked])
    hybrid = reciprocal_rank_fusion(dense_ranked, lexical_ranked, args.rrf_k)
    hybrid_recall = score_recall(valid, hybrid)
    print(f"Dense-only Recall@10: {dense_recall:.5f}", flush=True)
    print(f"BM25-only Recall@10: {lexical_recall:.5f}", flush=True)
    print(f"Hybrid RRF Recall@10: {hybrid_recall:.5f} ({len(valid):,} queries)", flush=True)
    return hybrid_recall


def validate_ltr(catalog, train, tokenizer, model, device, amp_dtype, args):
    """Train and validate a listwise reranker over E5 and BM25 candidates."""
    train_indices, valid_indices = make_split(train, args.validation_fraction, args.seed)
    rank_train = [train[index] for index in train_indices]
    valid = [train[index] for index in valid_indices]
    item_ids = [item["item_id"] for item in catalog]

    print("Fine-tuning E5 on the training split...", flush=True)
    fine_tune(train, tokenizer, model, device, amp_dtype, args, train_indices)
    print("Embedding catalog and generating dense candidates...", flush=True)
    product_vectors = embed_catalog(catalog, tokenizer, model, device, amp_dtype, args)
    dense_train = ranked_dense_candidates(
        rank_train, item_ids, product_vectors, tokenizer, model, device, amp_dtype, args, args.candidate_k
    )
    dense_valid = ranked_dense_candidates(
        valid, item_ids, product_vectors, tokenizer, model, device, amp_dtype, args, args.candidate_k
    )

    print("Building BM25 index and generating lexical candidates...", flush=True)
    bm25_index = BM25Index(bm25_product_text(item) for item in catalog)
    lexical_train = []
    for position, query in enumerate(rank_train, start=1):
        lexical_train.append(bm25_index.search(bm25_query_text(query), item_ids, k=args.candidate_k))
        if position % 2_000 == 0:
            print(f"BM25 training candidates: {position:,}/{len(rank_train):,}", flush=True)
    lexical_valid = []
    for position, query in enumerate(valid, start=1):
        lexical_valid.append(bm25_index.search(bm25_query_text(query), item_ids, k=args.candidate_k))
        if position % 500 == 0:
            print(f"BM25 validation candidates: {position:,}/{len(valid):,}", flush=True)

    train_candidates, train_features = rank_features(dense_train, lexical_train)
    valid_candidates, valid_features = rank_features(dense_valid, lexical_valid)
    weights, covered = fit_listwise_ranker(train_candidates, train_features, rank_train, args)
    predictions = rank_with_listwise_model(valid_candidates, valid_features, weights)
    dense_recall = score_recall(valid, [row[:TOP_K] for row in dense_valid])
    lexical_recall = score_recall(valid, [row[:TOP_K] for row in lexical_valid])
    hybrid_recall = score_recall(
        valid, reciprocal_rank_fusion(dense_valid, lexical_valid, args.rrf_k)
    )
    ltr_recall = score_recall(valid, predictions)
    candidate_coverage = sum(
        query["item_id"] in candidates for query, candidates in zip(valid, valid_candidates)
    ) / max(1, len(valid))
    print(f"Dense-only Recall@10: {dense_recall:.5f}", flush=True)
    print(f"BM25-only Recall@10: {lexical_recall:.5f}", flush=True)
    print(f"Equal-weight RRF Recall@10: {hybrid_recall:.5f}", flush=True)
    print(f"LTR candidate coverage@{args.candidate_k * 2}: {candidate_coverage:.5f}", flush=True)
    print(f"Listwise LTR Recall@10: {ltr_recall:.5f} ({len(valid):,} queries)", flush=True)
    print(f"LTR training groups covered: {covered:,}/{len(rank_train):,}", flush=True)
    return ltr_recall


def lexical_candidates(queries, bm25_index, item_ids, args, label):
    ranked = []
    for position, query in enumerate(queries, 1):
        ranked.append(bm25_index.search(bm25_query_text(query), item_ids, k=args.candidate_k))
        if position % 2_000 == 0:
            print(f"BM25 {label}: {position:,}/{len(queries):,}", flush=True)
    return ranked


def stage2_pipeline(catalog, train, test, tokenizer, model, device, amp_dtype, args):
    """Train encoder and reranker on disjoint query sets; evaluate or submit."""
    if test is None:
        train_indices, valid_indices = make_split(train, args.validation_fraction, args.seed)
        valid = [train[index] for index in valid_indices]
    else:
        train_indices = list(range(len(train)))
        random.Random(args.seed).shuffle(train_indices)
        valid = test
    n_rank = int(len(train_indices) * args.rerank_fraction)
    encoder_indices, rank_indices = train_indices[:-n_rank], train_indices[-n_rank:]
    rank_train = [train[index] for index in rank_indices]
    print(f"Encoder train={len(encoder_indices):,}; reranker train={len(rank_train):,}; "
          f"evaluation={len(valid):,}", flush=True)
    fine_tune(train, tokenizer, model, device, amp_dtype, args, encoder_indices)
    item_ids = [item["item_id"] for item in catalog]
    catalog_by_id = {item["item_id"]: item for item in catalog}
    product_vectors = embed_catalog(catalog, tokenizer, model, device, amp_dtype, args)
    dense_train, scores_train = dense_candidates_with_scores(
        rank_train, item_ids, product_vectors, tokenizer, model, device, amp_dtype, args
    )
    dense_valid, scores_valid = dense_candidates_with_scores(
        valid, item_ids, product_vectors, tokenizer, model, device, amp_dtype, args
    )
    bm25_index = BM25Index(bm25_product_text(item) for item in catalog)
    lexical_train = lexical_candidates(rank_train, bm25_index, item_ids, args, "train")
    lexical_valid = lexical_candidates(valid, bm25_index, item_ids, args, "evaluation")
    train_candidates, train_features = stage2_features(
        rank_train, dense_train, scores_train, lexical_train, catalog_by_id
    )
    valid_candidates, valid_features = stage2_features(
        valid, dense_valid, scores_valid, lexical_valid, catalog_by_id
    )
    weights, covered = fit_listwise_ranker(train_candidates, train_features, rank_train, args)
    predictions = rank_with_listwise_model(valid_candidates, valid_features, weights)
    print(f"Stage-2 training candidate coverage: {covered:,}/{len(rank_train):,}", flush=True)
    if test is None:
        print(f"Dense-only Recall@10: {score_recall(valid, [row[:TOP_K] for row in dense_valid]):.5f}", flush=True)
        print(f"BM25-only Recall@10: {score_recall(valid, [row[:TOP_K] for row in lexical_valid]):.5f}", flush=True)
        print(f"Stage-2 Recall@10: {score_recall(valid, predictions):.5f}", flush=True)
        covered_valid = sum(q["item_id"] in row for q, row in zip(valid, valid_candidates))
        print(f"Evaluation candidate coverage: {covered_valid:,}/{len(valid):,}", flush=True)
    else:
        write_submission(valid, predictions, args.output)
    return predictions


def fine_tune(train, tokenizer, model, device, amp_dtype, args, train_indices):
    catalog_by_id = {item["item_id"]: item for item in args.catalog}
    pairs = [
        (review_query(train[index], args.words_per_review), product_passage(catalog_by_id[train[index]["item_id"]]))
        for index in train_indices
    ]
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    steps_per_epoch = (len(pairs) + args.batch_size - 1) // args.batch_size
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_steps * args.warmup_fraction))

    def schedule(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    rng = random.Random(args.seed)
    global_step = 0
    for epoch in range(args.epochs):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        loss_total = 0.0
        batches = 0
        for start in range(0, len(order), args.batch_size):
            batch_indices = order[start : start + args.batch_size]
            if len(batch_indices) < 2:
                continue
            queries = [pairs[index][0] for index in batch_indices]
            products = [pairs[index][1] for index in batch_indices]
            optimizer.zero_grad(set_to_none=True)
            q_vectors = encode_texts(
                queries, "query: ", tokenizer, model, device, amp_dtype,
                args.max_query_length, len(queries), with_grad=True,
            )
            p_vectors = encode_texts(
                products, "passage: ", tokenizer, model, device, amp_dtype,
                args.max_product_length, len(products), with_grad=True,
            )
            logits = (q_vectors @ p_vectors.T) * args.contrastive_scale
            labels = torch.arange(len(batch_indices), device=device)
            loss = F.cross_entropy(logits, labels)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            loss_total += float(loss.detach().item())
            batches += 1
            global_step += 1
            if global_step % args.log_every == 0:
                print(
                    f"epoch={epoch + 1}/{args.epochs} step={global_step}/{total_steps} "
                    f"loss={loss_total / max(1, batches):.4f} lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )
        print(
            f"Epoch {epoch + 1}: mean loss={loss_total / max(1, batches):.4f}",
            flush=True,
        )
    return model


def write_submission(queries, predictions, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["query_id"] + [f"item_id_{rank}" for rank in range(1, TOP_K + 1)]
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for query, ranked in zip(queries, predictions):
            row = {"query_id": query["query_id"]}
            row.update({f"item_id_{rank}": item_id for rank, item_id in enumerate(ranked, 1)})
            writer.writerow(row)
    print(f"Saved {len(queries):,} rows to {output}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dense_validate", "finetune_validate", "hybrid_validate", "ltr_validate", "review_mean_validate", "stage2_validate", "stage2_submit", "submit"), required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/home/ec2-user/SageMaker/hf"))
    parser.add_argument("--output", type=Path, default=Path("outputs/2025320513_final.csv"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--inference-batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-query-length", type=int, default=512)
    parser.add_argument("--max-product-length", type=int, default=384)
    parser.add_argument("--words-per-review", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-fraction", type=float, default=0.06)
    parser.add_argument("--contrastive-scale", type=float, default=20.0)
    parser.add_argument("--candidate-k", type=int, default=100)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--ltr-epochs", type=int, default=20)
    parser.add_argument("--ltr-batch-size", type=int, default=256)
    parser.add_argument("--ltr-learning-rate", type=float, default=0.03)
    parser.add_argument("--rerank-fraction", type=float, default=0.25)
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    catalog = load_json(args.data_dir / "catalog.json")
    if len(catalog) != 50_000:
        raise ValueError(f"Expected 50,000 catalog items, found {len(catalog):,}")
    item_ids = [item["item_id"] for item in catalog]
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("Catalog item_id values must be unique")
    train = load_json(args.data_dir / "train_gold.json")
    if len(train) != 20_000:
        raise ValueError(f"Expected 20,000 training instances, found {len(train):,}")
    args.catalog = catalog
    tokenizer, model, device, amp_dtype = load_encoder(args.cache_dir)

    if args.mode == "dense_validate":
        validate_dense(catalog, train, tokenizer, model, device, amp_dtype, args)
        return

    if args.mode == "finetune_validate":
        train_indices, valid_indices = make_split(train, args.validation_fraction, args.seed)
        model = fine_tune(train, tokenizer, model, device, amp_dtype, args, train_indices)
        valid = [train[index] for index in valid_indices]
        product_vectors = embed_catalog(catalog, tokenizer, model, device, amp_dtype, args)
        predictions = ranked_predictions(
            valid, item_ids, product_vectors, tokenizer, model, device, amp_dtype, args
        )
        recall = score_recall(valid, predictions)
        print(f"Fine-tuned validation Recall@10: {recall:.5f} ({len(valid):,} queries)", flush=True)
        return

    if args.mode == "hybrid_validate":
        validate_hybrid(catalog, train, tokenizer, model, device, amp_dtype, args)
        return

    if args.mode == "ltr_validate":
        validate_ltr(catalog, train, tokenizer, model, device, amp_dtype, args)
        return

    if args.mode == "review_mean_validate":
        validate_review_mean(catalog, train, tokenizer, model, device, amp_dtype, args)
        return


    if args.mode in ("stage2_validate", "stage2_submit"):
        test = None
        if args.mode == "stage2_submit":
            test = load_json(args.data_dir / "test_queries.json")
            if len(test) != 19_858:
                raise ValueError(f"Expected 19,858 test queries, found {len(test):,}")
        stage2_pipeline(catalog, train, test, tokenizer, model, device, amp_dtype, args)
        return

    model = fine_tune(train, tokenizer, model, device, amp_dtype, args, list(range(len(train))))
    test = load_json(args.data_dir / "test_queries.json")
    if len(test) != 19_858:
        raise ValueError(f"Expected 19,858 test queries, found {len(test):,}")
    product_vectors = embed_catalog(catalog, tokenizer, model, device, amp_dtype, args)
    predictions = ranked_predictions(
        test, item_ids, product_vectors, tokenizer, model, device, amp_dtype, args
    )
    write_submission(test, predictions, args.output)


if __name__ == "__main__":
    main()
