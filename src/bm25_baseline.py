"""A small, dependency-free BM25 baseline for the DATA304 final project."""

from __future__ import annotations

import argparse
import array
import csv
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np


SEED = 42
TOP_K = 10
TOKEN_RE = re.compile(r"[a-z0-9]+")


def load_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def product_text(product: dict) -> str:
    """Give title/store more influence by repeating them in the indexed text."""
    title = product.get("title") or ""
    store = product.get("store") or ""
    features = product.get("features") or ""
    description = product.get("description") or ""
    return f"{title} {title} {store} {store} {features} {description}"


def query_text(instance: dict) -> str:
    return " ".join(review.get("text", "") for review in instance.get("reviews", []))


class BM25Index:
    """BM25 index backed by compact integer arrays of document postings."""

    def __init__(self, documents: Iterable[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_lengths: list[int] = []
        document_frequency: Counter[str] = Counter()
        postings: dict[str, tuple[array.array, array.array]] = {}
        total_length = 0

        for doc_id, text in enumerate(documents):
            term_frequencies = Counter(tokenize(text))
            doc_length = sum(term_frequencies.values())
            self.doc_lengths.append(doc_length)
            total_length += doc_length
            for term, frequency in term_frequencies.items():
                if term not in postings:
                    postings[term] = (array.array("I"), array.array("I"))
                doc_ids, term_frequencies_for_term = postings[term]
                doc_ids.append(doc_id)
                term_frequencies_for_term.append(frequency)
                document_frequency[term] += 1

        self.document_count = len(self.doc_lengths)
        self.average_length = total_length / max(1, self.document_count)
        self.doc_lengths_array = np.asarray(self.doc_lengths, dtype=np.float32)
        self.postings = postings
        self.idf = {
            term: math.log(1.0 + (self.document_count - df + 0.5) / (df + 0.5))
            for term, df in document_frequency.items()
        }

    def search(self, text: str, item_ids: list[str], k: int = TOP_K) -> list[str]:
        scores = np.zeros(self.document_count, dtype=np.float32)
        # Query term frequency is capped to avoid five repeated reviews dominating.
        query_terms = Counter(tokenize(text))
        for term in query_terms:
            posting = self.postings.get(term)
            if posting is None:
                continue
            doc_ids, term_frequencies = posting
            doc_ids = np.frombuffer(doc_ids, dtype=np.uint32)
            term_frequencies = np.frombuffer(term_frequencies, dtype=np.uint32).astype(np.float32)
            idf = self.idf[term]
            length_norm = self.k1 * (
                1.0 - self.b + self.b * self.doc_lengths_array[doc_ids] / self.average_length
            )
            scores[doc_ids] += idf * (term_frequencies * (self.k1 + 1.0)) / (
                term_frequencies + length_norm
            )

        candidates = np.flatnonzero(scores > 0)
        if len(candidates) > k:
            candidate_scores = scores[candidates]
            top_positions = np.argpartition(candidate_scores, -k)[-k:]
            candidates = candidates[top_positions]
        ranked_doc_ids = sorted(candidates.tolist(), key=lambda doc_id: (-float(scores[doc_id]), doc_id))
        result = [item_ids[doc_id] for doc_id in ranked_doc_ids[:k]]
        # Degenerate queries can match fewer than k documents. Fill deterministically.
        if len(result) < k:
            used = set(result)
            result.extend(item_id for item_id in item_ids if item_id not in used and len(result) < k)
        return result


def build_index(catalog: list[dict]) -> tuple[BM25Index, list[str]]:
    item_ids = [item["item_id"] for item in catalog]
    index = BM25Index(product_text(item) for item in catalog)
    return index, item_ids


def validate(index: BM25Index, item_ids: list[str], train: list[dict], fraction: float) -> None:
    rng = random.Random(SEED)
    indices = list(range(len(train)))
    rng.shuffle(indices)
    n_valid = max(1, int(len(indices) * fraction))
    valid_indices = indices[:n_valid]
    hits = 0
    started = time.time()
    for position, train_idx in enumerate(valid_indices, start=1):
        example = train[train_idx]
        predictions = index.search(query_text(example), item_ids)
        hits += example["item_id"] in predictions
        if position % 500 == 0:
            print(f"Validated {position:,}/{n_valid:,} queries")
    print(f"Validation Recall@10: {hits / n_valid:.5f} ({hits:,}/{n_valid:,})")
    print(f"Validation queries: {n_valid:,}; elapsed: {time.time() - started:.1f}s")


def make_submission(index: BM25Index, item_ids: list[str], test: list[dict], output: Path) -> None:
    fieldnames = ["query_id"] + [f"item_id_{rank}" for rank in range(1, TOP_K + 1)]
    started = time.time()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for position, instance in enumerate(test, start=1):
            predictions = index.search(query_text(instance), item_ids)
            row = {"query_id": instance["query_id"]}
            row.update({f"item_id_{rank}": item_id for rank, item_id in enumerate(predictions, 1)})
            writer.writerow(row)
            if position % 1000 == 0:
                print(f"Predicted {position:,}/{len(test):,} test queries")
    print(f"Saved {len(test):,} rows to {output}")
    print(f"Test prediction elapsed: {time.time() - started:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("validate", "test"), default="validate")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/2025320513_bm25.csv"))
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()

    catalog = load_json(args.data_dir / "catalog.json")
    if len(catalog) != 50_000:
        raise ValueError(f"Expected 50,000 catalog items, found {len(catalog):,}")
    print(f"Building BM25 index for {len(catalog):,} products...")
    started = time.time()
    index, item_ids = build_index(catalog)
    print(f"Index built in {time.time() - started:.1f}s")

    if args.mode == "validate":
        train = load_json(args.data_dir / "train_gold.json")
        validate(index, item_ids, train, args.validation_fraction)
    else:
        test = load_json(args.data_dir / "test_queries.json")
        if len(test) != 19_858:
            raise ValueError(f"Expected 19,858 test queries, found {len(test):,}")
        make_submission(index, item_ids, test, args.output)


if __name__ == "__main__":
    main()
