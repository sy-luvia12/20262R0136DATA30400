"""Probe: LambdaRank on cached test candidates, excluding products linked to training reviews."""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1] / "src"))  # shared modules live in src/
import json, pickle
import numpy as np
from lightgbm import LGBMRanker
import dense_retrieval as dr
cache = pickle.load(open('outputs/category_cache_submit.pkl', 'rb'))
train = json.load(open('data/train_gold.json'))
test = json.load(open('data/test_queries.json'))
assert [q['query_id'] for q in test] == cache['eval_query_ids']
seen = {q['item_id'] for q in train}
X, Y, G = [], [], []
for c, f, g in zip(cache['train_candidates'], cache['train_features'], cache['train_gold']):
    if g in c:
        X.append(f); Y.append((np.array(c) == g).astype(int)); G.append(len(c))
m = LGBMRanker(objective='lambdarank', n_estimators=150, learning_rate=0.05, num_leaves=31,
               min_child_samples=40, max_bin=63, random_state=42, n_jobs=8, verbosity=-1)
m.fit(np.concatenate(X), np.concatenate(Y), group=G)
preds = []
for c, f in zip(cache['eval_candidates'], cache['eval_features']):
    order = np.argsort(-m.predict(f), kind='stable')
    ranked = [c[i] for i in order if c[i] not in seen]
    preds.append(ranked[:10])
print('short rows', sum(len(p) < 10 for p in preds))
dr.write_submission(test, preds, __import__('pathlib').Path('outputs/2025320513_v04.csv'))
