"""Validate a Kaggle submission file: header, query order, 10 distinct catalog items per row."""
import csv
import json
import sys
from pathlib import Path

data = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data")
train = json.loads((data / "train_gold.json").read_text())
test = json.loads((data / "test_queries.json").read_text())
catalog = {item["item_id"] for item in json.loads((data / "catalog.json").read_text())}
seen = {q["item_id"] for q in train}

rows = list(csv.reader(open(sys.argv[1], newline="")))
assert rows[0] == ["query_id"] + [f"item_id_{i}" for i in range(1, 11)], rows[0]
body = rows[1:]
assert [r[0] for r in body] == [q["query_id"] for q in test], "query order differs from test_queries.json"
assert all(len(set(r[1:])) == 10 and all(x in catalog for x in r[1:]) for r in body), "bad item ids"
share = sum(x in seen for r in body for x in r[1:]) / (10 * len(body))
print(f"rows {len(body)} train-item share {share:.4f} OK")
