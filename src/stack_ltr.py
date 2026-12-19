"""Learning-to-rank stacker (LightGBM LambdaRank) over the dense + metadata-twin candidates (CPU).

The hand-tuned final score (product cosine + metadata twin + dual-softmax) is replaced by a ranker
trained on the 4,000 held-out training queries. Each (query, candidate) pair gets features from
signals the hand-tuned score ignores or mixes with fixed weights:

  dense      product cosine, its rank, gap to the query's best cosine
  twin       metadata-aware twin probability mass for the product, best twin cosine, metadata gaps
             (review year, helpful votes, verified share, length, rating) to that labeled set
  fused      the hand-tuned score, its row log-softmax and column (dual-softmax) term
  category   category-path classifiers trained on the provided labels: reviews -> category and
             product text -> category (labeled training products use their true path)
  lexical    BM25 of the reviews against the product text, store name mentioned in the reviews,
             shared numbers (sizes, counts, model numbers) between reviews and title
  prior      product is labeled (has a known review set / category); cross-encoder score (optional)

Validation mirrors the test setting: query = 3 reviews of a held-out product; for half of them the
other 2 reviews are added as a labeled review set (the product is "seen", like ~half of the test
products), and those products count as labeled for the category feature, the rest do not.

  python src/stack_ltr.py val  --dump work/val/r5_twdump_val.npz                  # 5-fold CV recall
  python src/stack_ltr.py test --dump work/val/r5_twdump_val.npz \
      --test-dumps work/full/r5_twdump_test.npz work/full/r7_twdump_test.npz --output out.csv
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

import numpy as np

import tune_meta as tm
from bm25_baseline import BM25Index, product_text as bm25_product_text, tokenize as bm25_tokenize
from dense_retrieval import product_passage, review_query

SEED = 42
NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
FEATURE_NAMES = [
    "cos", "cos_rank", "cos_gap", "in_dense",
    "tw_mass", "tw_cos", "tw_has", *[f"tw_gap_{f}" for f in tm.FEATURES],
    "fused", "fused_rank", "row_lsm", "col_term", "final", "final_rank",
    "cat_q_score", "cat_dot", "cat_top_match", "cat_l1_match", "prod_labeled",
    "bm25", "bm25_rank", "store_hit", "num_overlap", "title_overlap",
    "ce",
]


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)


# ----------------------------------------------------------------------------- queries
def split_queries(mode, train, test):
    """Queries in dump order, the review subset used as the query, and labeled product indices."""
    if mode == "test":
        return [q["reviews"] for q in test], [q["query_id"] for q in test]
    train_idx, valid_idx = tm.make_split(train, 0.2, SEED)
    eval_q = [train[i] for i in valid_idx]
    return [q["reviews"][:3] for q in eval_q], [q["query_id"] for q in eval_q]


def labeled_items(mode, train, item_index, d):
    """Products whose category path is known at prediction time."""
    if mode == "test":
        return {item_index[q["item_id"]] for q in train}
    train_idx, valid_idx = tm.make_split(train, 0.2, SEED)
    known = {item_index[train[i]["item_id"]] for i in train_idx}
    known |= {int(d["gold"][n]) for n in np.flatnonzero(d["mask"])}  # twinned held-out products
    return known


# ----------------------------------------------------------------------------- category
def category_features(mode, catalog, train, item_index, query_reviews, known):
    """Decision scores of a reviews->category and a product->category LinearSVC (leaf level)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC

    train_idx = range(len(train)) if mode == "test" else tm.make_split(train, 0.2, SEED)[0]
    rows = [train[i] for i in train_idx]
    labels = np.array([r["category_path"] for r in rows])

    def fit(texts, y):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True,
                              dtype=np.float32, strip_accents="unicode")
        clf = LinearSVC(C=0.5, random_state=SEED).fit(vec.fit_transform(texts), y)
        return vec, clf

    vq, cq = fit([review_query(r) for r in rows], labels)
    q_dec = cq.decision_function(vq.transform([review_query({"reviews": r}) for r in query_reviews]))
    vp, cp = fit([product_passage(catalog[item_index[r["item_id"]]]) for r in rows], labels)
    assert list(cq.classes_) == list(cp.classes_)
    classes = list(cq.classes_)
    p_dec = cp.decision_function(vp.transform([product_passage(it) for it in catalog]))
    p_top = p_dec.argmax(1)
    true_cls = {item_index[r["item_id"]]: classes.index(r["category_path"]) for r in train
                if r["category_path"] in classes}
    for i in known:  # labeled products: the true path replaces the prediction
        if i in true_cls:
            p_top[i] = true_cls[i]
    top_level = np.array([c.split(" > ")[0] for c in classes])
    return q_dec.astype(np.float32), p_dec.astype(np.float32), p_top, top_level


def softmax(x, t):
    x = x / t
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


# ----------------------------------------------------------------------------- lexical
class Lexical:
    def __init__(self, catalog):
        self.bm25 = BM25Index(bm25_product_text(it) for it in catalog)
        self.store = [bm25_tokenize(it.get("store") or "") for it in catalog]
        self.title_tok = [set(bm25_tokenize(it.get("title") or "")) for it in catalog]
        self.title_num = [set(NUM_RE.findall(it.get("title") or "")) for it in catalog]

    def scores(self, text):
        out = np.zeros(self.bm25.document_count, dtype=np.float32)
        for term in set(bm25_tokenize(text)):
            posting = self.bm25.postings.get(term)
            if posting is None:
                continue
            ids = np.frombuffer(posting[0], dtype=np.uint32)
            tf = np.frombuffer(posting[1], dtype=np.uint32).astype(np.float32)
            norm = self.bm25.k1 * (1 - self.bm25.b + self.bm25.b * self.bm25.doc_lengths_array[ids]
                                   / self.bm25.average_length)
            out[ids] += self.bm25.idf[term] * tf * (self.bm25.k1 + 1) / (tf + norm)
        return out


# ----------------------------------------------------------------------------- features
def build(d, q_meta, t_meta, query_reviews, cat, lex, known, args, ce=None):
    """Candidates (Q, K) and features (Q, K, F) from one model's twin dump."""
    beta, temp, gammas = args.beta, args.temp, np.asarray(args.gammas, dtype=np.float64)
    idx, fused = tm.twin_scores(d, q_meta, t_meta, beta, temp, gammas)
    K = args.cands
    idx, fused = idx[:, :K], fused[:, :K]
    row = tm.log_softmax_rows(fused / 0.02)
    col = tm.column_normalise(idx, fused, 0.05)
    final = row + col
    # twin components per product
    logits = d["tw_cos"].astype(np.float64) / temp
    gaps = np.abs(q_meta[:, None, :] - t_meta[d["tw_idx"]])
    logits -= gaps @ gammas
    prob = softmax(logits, 1.0)
    tw_item = d["item_of_t"][d["tw_idx"]]
    q_dec, p_dec, p_top, top_level = cat
    q_prob = softmax(q_dec, 0.1)
    F = np.zeros((len(idx), K, len(FEATURE_NAMES)), dtype=np.float32)
    for q in range(len(idx)):
        cand = idx[q]
        dense = dict(zip(d["p_idx"][q].tolist(), d["p_score"][q].tolist()))
        dense_rank = {j: r for r, j in enumerate(d["p_idx"][q].tolist())}
        floor = float(d["p_score"][q][-1])
        mass, best_cos, best_gap = {}, {}, {}
        for n, j in enumerate(tw_item[q].tolist()):
            mass[j] = mass.get(j, 0.0) + prob[q, n] * beta
            if j not in best_cos:
                best_cos[j] = float(d["tw_cos"][q, n]); best_gap[j] = gaps[q, n]
        text = " ".join(r.get("text") or "" for r in query_reviews[q])
        low = text.lower()
        tok = set(bm25_tokenize(text))
        nums = set(NUM_RE.findall(text))
        bm = lex.scores(text)
        bm_c = bm[cand]
        bm_rank = (-bm_c).argsort().argsort()
        cos = np.array([dense.get(j, floor) for j in cand.tolist()])
        p_prob = softmax(p_dec[cand], 0.1)
        fr = (-fused[q]).argsort().argsort()
        fin_r = (-final[q]).argsort().argsort()
        for k, j in enumerate(cand.tolist()):
            store = lex.store[j]
            g = best_gap.get(j, np.full(len(tm.FEATURES), np.nan))
            F[q, k] = [
                cos[k], dense_rank.get(j, len(dense)), cos[k] - cos.max(), j in dense,
                mass.get(j, 0.0), best_cos.get(j, np.nan), j in best_cos, *g,
                fused[q, k], fr[k], row[q, k], col[q, k], final[q, k], fin_r[k],
                q_dec[q, p_top[j]], float(q_prob[q] @ p_prob[k]), q_dec[q].argmax() == p_top[j],
                top_level[q_dec[q].argmax()] == top_level[p_top[j]], j in known,
                bm_c[k], bm_rank[k], bool(store) and " ".join(store) in low,
                len(nums & lex.title_num[j]), len(tok & lex.title_tok[j]) / (1 + len(lex.title_tok[j])),
                np.nan if ce is None else ce[q].get(j, np.nan),
            ]
        if q % 2000 == 0:
            print(f"features {q:,}/{len(idx):,}", flush=True)
    return idx, F


# score-like features whose scale depends on how many reviews the query has (3 in validation, 5 in
# test): with --relative they become the gap to the query's best candidate
SCALE_FEATURES = ("cos", "tw_mass", "tw_cos", "fused", "row_lsm", "col_term", "final",
                  "cat_q_score", "cat_dot", "bm25", "ce")


def relative(F):
    F = F.copy()
    for n in (FEATURE_NAMES.index(f) for f in SCALE_FEATURES):
        col = F[:, :, n]
        F[:, :, n] = col - np.nanmax(np.where(np.isnan(col), -np.inf, col), axis=1, keepdims=True)
    return F


def ce_lookup(ret_path, ce_path):
    ids = np.load(ret_path)["eval_idx"]
    ce = np.load(ce_path)
    return [dict(zip(ids[q, :ce.shape[1]].tolist(), ce[q].tolist())) for q in range(len(ce))]


def ranker():
    from lightgbm import LGBMRanker
    return LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=31,
                      min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                      lambdarank_truncation_level=20, random_state=SEED, n_jobs=8, verbosity=-1)


def fit(model, idx, F, gold, rows):
    keep = [q for q in rows if gold[q] in idx[q]]  # queries without the gold product carry no signal
    X = F[keep].reshape(-1, F.shape[2])
    y = (idx[keep] == gold[keep, None]).astype(np.int32).ravel()
    model.fit(X, y, group=[F.shape[1]] * len(keep))
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("val", "test"))
    ap.add_argument("--dump", type=Path, required=True, help="validation twin dump (training data)")
    ap.add_argument("--test-dumps", type=Path, nargs="*", default=[])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--beta", type=float, default=0.2)
    ap.add_argument("--temp", type=float, default=0.02)
    ap.add_argument("--gammas", type=float, nargs=len(tm.FEATURES), default=[4, 4, 4, 0, 0])
    ap.add_argument("--cands", type=int, default=50)
    ap.add_argument("--drop", nargs="*", default=[], help="feature names to leave out (ablation)")
    ap.add_argument("--val-ce", type=Path, nargs=2, metavar=("RET", "CE"))
    ap.add_argument("--test-ce", type=Path, nargs=2, metavar=("RET", "CE"))
    ap.add_argument("--relative", action="store_true", help="per-query gaps instead of raw scores")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    seed_everything()

    catalog = tm.load_json(args.data_dir / "catalog.json")
    train = tm.load_json(args.data_dir / "train_gold.json")
    test = tm.load_json(args.data_dir / "test_queries.json")
    item_index = {it["item_id"]: n for n, it in enumerate(catalog)}
    lex = Lexical(catalog)
    print("BM25 index ready", flush=True)
    use = [n for n, f in enumerate(FEATURE_NAMES) if f not in args.drop]

    d = dict(np.load(args.dump))
    q_meta, t_meta, qids = tm.build_meta("val", args.data_dir)
    assert list(d["qid"]) == qids
    reviews, _ = split_queries("val", train, test)
    known = labeled_items("val", train, item_index, d)
    cat = category_features("val", catalog, train, item_index, reviews, known)
    print("category classifiers ready (val)", flush=True)
    ce = ce_lookup(*args.val_ce) if args.val_ce else None
    idx, F = build(d, q_meta, t_meta, reviews, cat, lex, known, args, ce)
    if args.relative:
        F = relative(F)
    F = F[:, :, use]
    gold, mask = d["gold"], d["mask"].astype(bool)
    base = tm.recall(tm.final_rank(*tm.twin_scores(d, q_meta, t_meta, args.beta, args.temp, args.gammas)), gold, mask)
    print("hand-tuned final  R@10 all/twinned/untwinned", [round(float(x), 5) for x in base])
    print(f"gold within top-{args.cands} candidates: {np.mean((idx == gold[:, None]).any(1)):.4f}")

    if args.mode == "val":
        folds = np.arange(len(idx)) % 5
        np.random.RandomState(SEED).shuffle(folds)
        ranked = np.zeros((len(idx), 10), dtype=np.int64)
        imp = np.zeros(len(use))
        for f in range(5):
            m = fit(ranker(), idx, F, gold, np.flatnonzero(folds != f))
            imp += m.booster_.feature_importance("gain")
            te = np.flatnonzero(folds == f)
            s = m.predict(F[te].reshape(-1, F.shape[2])).reshape(len(te), -1)
            ranked[te] = np.take_along_axis(idx[te], np.argsort(-s, 1, kind="stable")[:, :10], 1)
        print("LambdaRank 5-fold R@10 all/twinned/untwinned", [round(float(x), 5) for x in tm.recall(ranked, gold, mask)])
        for n in np.argsort(-imp):
            print(f"  {FEATURE_NAMES[use[n]]:14s} {imp[n] / imp.sum():.3f}")
        return

    model = fit(ranker(), idx, F, gold, range(len(idx)))
    q_meta, t_meta, qids = tm.build_meta("test", args.data_dir)
    reviews, _ = split_queries("test", train, test)
    known = labeled_items("test", train, item_index, None)
    cat = category_features("test", catalog, train, item_index, reviews, known)
    print("category classifiers ready (test)", flush=True)
    ce = ce_lookup(*args.test_ce) if args.test_ce else None
    parts = []
    for path in args.test_dumps:
        dt = dict(np.load(path))
        assert list(dt["qid"]) == qids
        ti, TF = build(dt, q_meta, t_meta, reviews, cat, lex, known, args, ce)
        if args.relative:
            TF = relative(TF)
        share = np.mean([j in known for j in ti[:, :10].ravel()])
        print(f"{path.name}: labeled-product share in the hand-tuned top-10 {share:.4f}", flush=True)
        s = model.predict(TF[:, :, use].reshape(-1, len(use))).reshape(len(ti), -1)
        s = (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-6)  # per-query z-score
        parts.append((ti, s))
    i, s = parts[0]
    for n, (ti, ts) in enumerate(parts[1:], start=2):
        i, s = tm.blend((i, s), (ti, ts), 1.0 / n)  # running mean over the test dumps
    order = np.argsort(-s, 1, kind="stable")[:, :10]
    top = np.take_along_axis(i, order, 1)
    print(f"labeled-product share in the stacker top-10 {np.mean([j in known for j in top.ravel()]):.4f}")
    ids = [it["item_id"] for it in catalog]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{k}" for k in range(1, 11)])
        for qid, row in zip(qids, top):
            w.writerow([qid] + [ids[j] for j in row])
    print(f"Saved {len(qids):,} rows to {args.output}")


if __name__ == "__main__":
    main()
