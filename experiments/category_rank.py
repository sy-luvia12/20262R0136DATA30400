"""Category-aware two-stage retrieval with disjoint encoder/ranker training."""

from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1] / "src"))  # shared modules live in src/

import argparse
import pickle
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

import dense_retrieval as dr
from bm25_baseline import BM25Index, product_text as bm25_product_text


def category_predictions(catalog, train, encoder_indices, rank_train, evaluation):
    by_id = {item["item_id"]: item for item in catalog}
    training = [train[index] for index in encoder_indices]
    product_train = [dr.product_passage(by_id[row["item_id"]]) for row in training]
    query_train = [dr.review_query(row) for row in training]
    product_all = [dr.product_passage(item) for item in catalog]
    query_all = [dr.review_query(row) for row in [*rank_train, *evaluation]]
    results = []
    for depth in (1, 2, 99):
        labels = np.array([
            " > ".join(row["category_path"].split(" > ")[:depth])
            for row in training
        ])
        predicted = []
        for train_text, all_text in ((product_train, product_all), (query_train, query_all)):
            vec = TfidfVectorizer(
                ngram_range=(1, 2), min_df=2, max_features=100_000,
                sublinear_tf=True, dtype=np.float32, strip_accents="unicode",
            )
            x_train = vec.fit_transform(train_text)
            classifier = LinearSVC(C=1.0, random_state=42).fit(x_train, labels)
            predicted.append(classifier.predict(vec.transform(all_text)))
        results.append((predicted[0], predicted[1]))
        print(f"Predicted category depth {depth}; classes={len(set(labels))}", flush=True)
    return results


def append_category_features(feature_rows, candidate_rows, query_start, predictions, item_index):
    augmented = []
    for row_index, (features, candidates) in enumerate(zip(feature_rows, candidate_rows)):
        category = np.zeros((len(candidates), len(predictions)), dtype=np.float32)
        for depth_index, (product_labels, query_labels) in enumerate(predictions):
            label = query_labels[query_start + row_index]
            category[:, depth_index] = [
                float(product_labels[item_index[item_id]] == label) for item_id in candidates
            ]
        augmented.append(np.concatenate([features, category], axis=1))
    return augmented


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("validate", "submit"), required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/2025320513_v04.csv"))
    parser.add_argument("--candidate-k", type=int, default=100)
    args = parser.parse_args()
    dr.seed_everything(42)
    catalog = dr.load_json(args.data_dir / "catalog.json")
    train = dr.load_json(args.data_dir / "train_gold.json")
    if args.mode == "validate":
        train_indices, valid_indices = dr.make_split(train, 0.2, 42)
        evaluation = [train[index] for index in valid_indices]
    else:
        train_indices = list(range(len(train)))
        random.Random(42).shuffle(train_indices)
        evaluation = dr.load_json(args.data_dir / "test_queries.json")
    n_rank = len(train_indices) // 4
    encoder_indices = train_indices[:-n_rank]
    rank_train = [train[index] for index in train_indices[-n_rank:]]
    print(f"Encoder={len(encoder_indices)} ranker={len(rank_train)} eval={len(evaluation)}", flush=True)
    original_argv = sys.argv
    try:
        sys.argv = ["dense_retrieval.py", "--mode", "stage2_validate"]
        base_args = dr.parse_args()
    finally:
        sys.argv = original_argv
    base_args.catalog = catalog
    base_args.candidate_k = args.candidate_k
    tokenizer, model, device, amp_dtype = dr.load_encoder(base_args.cache_dir)
    dr.fine_tune(train, tokenizer, model, device, amp_dtype, base_args, encoder_indices)
    item_ids = [item["item_id"] for item in catalog]
    item_index = {item_id: index for index, item_id in enumerate(item_ids)}
    product_vectors = dr.embed_catalog(catalog, tokenizer, model, device, amp_dtype, base_args)
    dense_train, scores_train = dr.dense_candidates_with_scores(
        rank_train, item_ids, product_vectors, tokenizer, model, device, amp_dtype, base_args
    )
    dense_eval, scores_eval = dr.dense_candidates_with_scores(
        evaluation, item_ids, product_vectors, tokenizer, model, device, amp_dtype, base_args
    )
    bm25 = BM25Index(bm25_product_text(item) for item in catalog)
    lexical_train = dr.lexical_candidates(rank_train, bm25, item_ids, base_args, "train")
    lexical_eval = dr.lexical_candidates(evaluation, bm25, item_ids, base_args, "evaluation")
    catalog_by_id = {item["item_id"]: item for item in catalog}
    train_candidates, train_features = dr.stage2_features(
        rank_train, dense_train, scores_train, lexical_train, catalog_by_id
    )
    eval_candidates, eval_features = dr.stage2_features(
        evaluation, dense_eval, scores_eval, lexical_eval, catalog_by_id
    )
    predictions = category_predictions(catalog, train, encoder_indices, rank_train, evaluation)
    train_features = append_category_features(train_features, train_candidates, 0, predictions, item_index)
    eval_features = append_category_features(eval_features, eval_candidates, len(rank_train), predictions, item_index)
    cache_path = Path("outputs") / f"category_cache_{args.mode}.pkl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as stream:
        pickle.dump({
            "train_candidates": train_candidates,
            "train_features": train_features,
            "train_gold": [row["item_id"] for row in rank_train],
            "eval_candidates": eval_candidates,
            "eval_features": eval_features,
            "eval_gold": [row.get("item_id") for row in evaluation],
            "eval_query_ids": [row["query_id"] for row in evaluation],
            "dense_eval": dense_eval,
        }, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved candidate feature cache to {cache_path}", flush=True)
    weights, covered = dr.fit_listwise_ranker(train_candidates, train_features, rank_train, base_args)
    ranked = dr.rank_with_listwise_model(eval_candidates, eval_features, weights)
    print(f"Ranker candidate coverage={covered}/{len(rank_train)}", flush=True)
    if args.mode == "validate":
        print(f"Dense Recall@10={dr.score_recall(evaluation, [x[:10] for x in dense_eval]):.5f}", flush=True)
        print(f"Category LTR Recall@10={dr.score_recall(evaluation, ranked):.5f}", flush=True)
        print(f"Eval candidate coverage={sum(q['item_id'] in c for q,c in zip(evaluation,eval_candidates))}/{len(evaluation)}", flush=True)
    else:
        dr.write_submission(evaluation, ranked, args.output)


if __name__ == "__main__":
    main()
