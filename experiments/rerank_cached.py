"""Compare LightGBM LambdaRank models on cached, leakage-free candidates."""

from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1] / "src"))  # shared modules live in src/

import argparse
import pickle
from pathlib import Path

import numpy as np
from lightgbm import LGBMRanker

import dense_retrieval as dr


def train_ranker(cache, feature_count, n_estimators):
    arrays, labels, groups = [], [], []
    for candidates, features, gold in zip(
        cache["train_candidates"], cache["train_features"], cache["train_gold"]
    ):
        if gold not in candidates:
            continue
        arrays.append(features[:, :feature_count])
        labels.append((np.asarray(candidates) == gold).astype(np.int32))
        groups.append(len(candidates))
    x = np.concatenate(arrays).astype(np.float32)
    y = np.concatenate(labels)
    model = LGBMRanker(
        objective="lambdarank", metric="ndcg", n_estimators=n_estimators,
        learning_rate=0.05, num_leaves=31, min_child_samples=40,
        max_bin=63, random_state=42, n_jobs=8, verbosity=-1,
    )
    model.fit(x, y, group=groups)
    print(f"Trained LambdaRank on {len(groups)} groups, {len(y)} candidates", flush=True)
    return model


def predict(cache, model, feature_count):
    predictions = []
    for candidates, features in zip(cache["eval_candidates"], cache["eval_features"]):
        scores = model.predict(features[:, :feature_count])
        order = np.argsort(-scores, kind="stable")[:10]
        predictions.append([candidates[index] for index in order])
    return predictions


def recall(cache, predictions):
    return float(np.mean([
        gold in row for gold, row in zip(cache["eval_gold"], predictions)
    ]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("validate", "submit"), required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--feature-count", type=int, default=8)
    parser.add_argument("--n-estimators", type=int, default=150)
    parser.add_argument("--output", type=Path, default=Path("outputs/2025320513_v04.csv"))
    args = parser.parse_args()
    cache_path = args.cache or Path(f"outputs/category_cache_{args.mode}.pkl")
    with cache_path.open("rb") as stream:
        cache = pickle.load(stream)
    counts = (5, 7, 8) if args.mode == "validate" else (args.feature_count,)
    for count in counts:
        model = train_ranker(cache, count, args.n_estimators)
        predictions = predict(cache, model, count)
        if args.mode == "validate":
            print(f"LambdaRank features={count} Recall@10={recall(cache, predictions):.5f}", flush=True)
        else:
            test = dr.load_json(Path("data/test_queries.json"))
            if [row["query_id"] for row in test] != cache["eval_query_ids"]:
                raise ValueError("Test query order differs from cached candidates")
            dr.write_submission(test, predictions, args.output)


if __name__ == "__main__":
    main()
