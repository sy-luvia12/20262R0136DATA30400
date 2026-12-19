"""Measure category prediction from reviews and product metadata without label leakage."""

from __future__ import annotations
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1] / "src"))  # shared modules live in src/

import argparse
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from dense_retrieval import load_json, make_split, product_passage, review_query


def category_label(path: str, depth: int) -> str:
    return " > ".join(path.split(" > ")[:depth])


def fit_and_score(train_texts, valid_texts, train_labels, valid_labels, label):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=100_000,
        sublinear_tf=True, dtype=np.float32, strip_accents="unicode",
    )
    x_train = vectorizer.fit_transform(train_texts)
    x_valid = vectorizer.transform(valid_texts)
    classifier = LinearSVC(C=1.0, random_state=42)
    classifier.fit(x_train, train_labels)
    scores = classifier.decision_function(x_valid)
    ranked = np.argsort(-scores, axis=1)
    top1 = classifier.classes_[ranked[:, 0]]
    top3 = classifier.classes_[ranked[:, :3]]
    accuracy = float(np.mean(top1 == valid_labels))
    accuracy3 = float(np.mean(np.any(top3 == valid_labels[:, None], axis=1)))
    print(f"{label}: top1={accuracy:.5f} top3={accuracy3:.5f} classes={len(classifier.classes_)}", flush=True)
    return top1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    catalog = load_json(args.data_dir / "catalog.json")
    train = load_json(args.data_dir / "train_gold.json")
    catalog_by_id = {item["item_id"]: item for item in catalog}
    train_indices, valid_indices = make_split(train, 0.2, 42)
    train_rows = [train[index] for index in train_indices]
    valid_rows = [train[index] for index in valid_indices]
    for depth in (1, 2, 99):
        train_labels = np.array([category_label(row["category_path"], depth) for row in train_rows])
        valid_labels = np.array([category_label(row["category_path"], depth) for row in valid_rows])
        train_products = [product_passage(catalog_by_id[row["item_id"]]) for row in train_rows]
        valid_products = [product_passage(catalog_by_id[row["item_id"]]) for row in valid_rows]
        print(f"Category depth={depth}", flush=True)
        product_predictions = fit_and_score(
            train_products, valid_products, train_labels, valid_labels, "product"
        )
        query_predictions = fit_and_score(
            [review_query(row) for row in train_rows],
            [review_query(row) for row in valid_rows],
            train_labels, valid_labels, "query",
        )
        print(f"predicted category agreement={np.mean(product_predictions == query_predictions):.5f}", flush=True)


if __name__ == "__main__":
    main()
