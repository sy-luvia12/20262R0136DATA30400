"""Content reranker: LambdaRank over review->product evidence, folded into the product cosine (CPU).

stack_ltr.py ranks everything at once and learned validation-only twin artefacts (in validation the gold
product's twin is 2 held-out reviews while every distractor twin is a full training set the encoder was
trained on), so it under-ranked labeled products on the test set. This script keeps the twin evidence in
the hand-tuned formula (tune_meta.py) and learns only how well the review text matches the product:

  dense cosine (gap to the query's best, rank), BM25 (gap, rank), category agreement of a
  reviews->category and a product->category classifier, store name in the reviews, shared numbers and
  title words

It is trained on the validation queries that have no twin (their gold product is unlabeled, like a
product no training review set points to), over the top-K dense candidates. The ranker score s
(z-scored per query) is folded into the dump: p_score <- p_score + lam * s for the top-K products, so
the twin, column normalisation, blend and cross-encoder steps run unchanged on the new dump.

  python src/content_ltr.py --val-dump work/val/r5_twdump_val.npz --lam 0.01 \
      --out-val work/val/r5c_twdump_val.npz                                     # CV predictions
  python src/content_ltr.py --val-dump work/val/r5_twdump_val.npz --lam 0.01 \
      --test-dumps work/full/r5_twdump_test.npz --out-test work/full/r5c_twdump_test.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm  # noqa: F401  load before torch (via stack_ltr): two OpenMP runtimes segfault on macOS
import numpy as np

import stack_ltr as sl
import tune_meta as tm
from bm25_baseline import tokenize as bm25_tokenize

FEATURES = ["cos_gap", "cos_rank", "bm25_gap", "bm25_rank", "cat_q_gap", "cat_dot_gap",
            "cat_top_match", "cat_l1_match", "store_hit", "num_overlap", "title_overlap"]


def splade_scores(idx, q_mat, p_mat):
    """SPLADE dot products of each query with its candidate products, shape (n, K)."""
    import scipy.sparse as sparse
    q_mat, p_mat = sparse.load_npz(q_mat), sparse.load_npz(p_mat).tocsr()
    assert q_mat.shape[0] == len(idx)
    out = np.zeros(idx.shape, dtype=np.float32)
    for q in range(len(idx)):
        out[q] = (p_mat[idx[q]] @ q_mat[q].T).toarray().ravel()
    return out


def add_splade(F, idx, q_mat, p_mat):
    return add_score(F, splade_scores(idx, q_mat, p_mat))


def add_score(F, s):
    """Three features from an extra per-candidate score: gap to the best, rank, ratio to the best."""
    rank = (s[:, None, :] > s[:, :, None]).sum(2)
    extra = np.stack([s - s.max(1, keepdims=True), rank, s / (s.max(1, keepdims=True) + 1e-6)], 2)
    return np.concatenate([F, extra.astype(np.float32)], 2)


def review_year(reviews):
    return float(np.mean([int(r["timestamp"]) for r in reviews])) / 1000 / 86400 / 365.25 + 1970


def product_years(mode, catalog, train, item_index):
    """Time-prediction model: when are a product's reviews written, judged from its catalog text?

    Ridge regression on word and character TF-IDF of the product passage, target = mean review year
    of the product's labeled review set (validation: the 16,000 training sets only). On the 4,000
    held-out products: correlation 0.725, mean absolute error 1.63 years (target std 3.1 years).
    """
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    from dense_retrieval import product_passage

    rows = list(range(len(train))) if mode == "test" else tm.make_split(train, 0.2, sl.SEED)[0]
    texts = [product_passage(it) for it in catalog]
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=300_000, sublinear_tf=True)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=300_000,
                            sublinear_tf=True)
    lab = [texts[item_index[train[i]["item_id"]]] for i in rows]
    words.fit(lab); chars.fit(lab)
    X = hstack([words.transform(texts), chars.transform(texts)]).tocsr()
    lab_idx = [item_index[train[i]["item_id"]] for i in rows]
    model = Ridge(alpha=1.0).fit(X[lab_idx], [review_year(train[i]["reviews"]) for i in rows])
    return model.predict(X)


def actual_years(mode, train, item_index, years):
    """Replace the predicted year by the observed one for products with a labeled review set.

    Same labeled sets as tune_meta.build_meta: in validation the 16,000 training sets plus reviews 4-5
    of the twinned held-out queries; in test all 20,000 training sets.
    """
    import random
    out = years.copy()
    if mode == "test":
        sets = [(q["item_id"], q["reviews"]) for q in train]
    else:
        train_idx, valid_idx = tm.make_split(train, 0.2, sl.SEED)
        eval_q = [train[i] for i in valid_idx]
        twinned = set(random.Random(sl.SEED).sample(range(len(eval_q)), len(eval_q) // 2))
        sets = [(train[i]["item_id"], train[i]["reviews"]) for i in train_idx]
        sets += [(eval_q[n]["item_id"], eval_q[n]["reviews"][3:5]) for n in sorted(twinned)]
    for item, revs in sets:
        out[item_index[item]] = review_year(revs)
    return out


def review_years(reviews):
    return np.array([int(r["timestamp"]) for r in reviews]) / 1000 / 86400 / 365.25 + 1970


def add_year_range(F, idx, reviews, years):
    """Spread of the query's review dates against the product year (defined for every product)."""
    ys = [review_years(r) for r in reviews]
    lo = np.array([y.min() for y in ys])[:, None] - years[idx]
    hi = np.array([y.max() for y in ys])[:, None] - years[idx]
    far = np.stack([(np.abs(y[None, :] - years[idx[q]][:, None]) > 2).sum(1) for q, y in enumerate(ys)])
    extra = np.stack([lo, hi, far], 2)
    return np.concatenate([F, extra.astype(np.float32)], 2)


def fit_avg(idx, F, gold, rows, seeds):
    """LambdaRank fits with different seeds; predictions are averaged after per-query z-scoring."""
    models = []
    for k in range(seeds):
        m = sl.ranker()
        m.set_params(random_state=sl.SEED + k)
        models.append(sl.fit(m, idx, F, gold, rows))
    return models


def predict_avg(models, F):
    flat = F.reshape(-1, F.shape[2])
    return np.mean([zscore(m.predict(flat).reshape(F.shape[0], -1)) for m in models], 0)


def add_years(F, idx, reviews, years):
    qy = np.array([review_year(r) for r in reviews])[:, None]
    diff = qy - years[idx]
    gap = np.abs(diff)
    extra = np.stack([gap, diff, gap - gap.min(1, keepdims=True)], 2)
    return np.concatenate([F, extra.astype(np.float32)], 2)


def features(d, reviews, cat, lex, K):
    q_dec, p_dec, p_top, top_level = cat
    q_prob = sl.softmax(q_dec, 0.1)
    idx = d["p_idx"][:, :K]
    cos = d["p_score"][:, :K].astype(np.float64)
    F = np.zeros((len(idx), K, len(FEATURES)), dtype=np.float32)
    for q in range(len(idx)):
        cand = idx[q]
        text = " ".join(r.get("text") or "" for r in reviews[q])
        low, tok, nums = text.lower(), set(bm25_tokenize(text)), set(sl.NUM_RE.findall(text))
        bm = lex.scores(text)[cand]
        cq = q_dec[q, p_top[cand]]
        cd = sl.softmax(p_dec[cand], 0.1) @ q_prob[q]
        qtop = q_dec[q].argmax()
        for k, j in enumerate(cand.tolist()):
            store = lex.store[j]
            F[q, k] = [cos[q, k] - cos[q, 0], k, bm[k] - bm.max(), (bm > bm[k]).sum(),
                       cq[k] - cq.max(), cd[k] - cd.max(), qtop == p_top[j],
                       top_level[qtop] == top_level[p_top[j]], bool(store) and " ".join(store) in low,
                       len(nums & lex.title_num[j]), len(tok & lex.title_tok[j]) / (1 + len(lex.title_tok[j]))]
        if q % 4000 == 0:
            print(f"features {q:,}/{len(idx):,}", flush=True)
    return idx, F


def zscore(s):
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-6)


def fold_in(d, s, lam, K):
    out = dict(d)
    p = d["p_score"].astype(np.float32).copy()
    p[:, :K] += lam * s
    order = np.argsort(-p, 1, kind="stable")  # keep the dump sorted by (new) product score
    out["p_score"] = np.take_along_axis(p, order, 1)
    out["p_idx"] = np.take_along_axis(d["p_idx"], order, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-dump", type=Path, required=True)
    ap.add_argument("--test-dumps", type=Path, nargs="*", default=[])
    ap.add_argument("--out-val", type=Path)
    ap.add_argument("--out-test", type=Path, nargs="*", default=[])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--cands", type=int, default=50)
    ap.add_argument("--lams", type=float, nargs="+", default=[0.0, 0.005, 0.01, 0.02, 0.04])
    ap.add_argument("--gammas", type=float, nargs=5, default=[4, 4, 4, 0, 0])
    ap.add_argument("--splade-cat", type=Path, help="local_splade.py catalog matrix (adds 3 SPLADE features)")
    ap.add_argument("--splade-val", type=Path, help="SPLADE matrix of the validation queries (dump order)")
    ap.add_argument("--splade-test", type=Path, help="SPLADE matrix of the test queries (dump order)")
    ap.add_argument("--colbert-val", type=Path, nargs="*", default=[],
                    help="colbert_rerank.py scores of the validation dump, one file per model")
    ap.add_argument("--colbert-test", type=Path, nargs="*", default=[],
                    help="colbert scores per test dump, model-major (model 1: dump 1, dump 2, ...; model 2: ...)")
    ap.add_argument("--year-feature", action="store_true", help="add predicted-product-time features")
    ap.add_argument("--year-actual", action="store_true",
                    help="with --year-feature: use the observed review year for labeled products")
    ap.add_argument("--year-range", action="store_true",
                    help="with --year-feature: add earliest/latest query review vs product year")
    ap.add_argument("--seeds", type=int, default=1, help="average this many ranker seeds")
    ap.add_argument("--test-scores", type=Path, nargs="*", default=[],
                    help="also save the raw z-scored test ranker scores (n, cands), one .npy per test dump")
    ap.add_argument("--save-scores", type=Path, help="save the cross-fitted validation ranker scores")
    args = ap.parse_args()
    sl.seed_everything()
    K = args.cands

    catalog = tm.load_json(args.data_dir / "catalog.json")
    train = tm.load_json(args.data_dir / "train_gold.json")
    test = tm.load_json(args.data_dir / "test_queries.json")
    item_index = {it["item_id"]: n for n, it in enumerate(catalog)}
    lex = sl.Lexical(catalog)
    d = dict(np.load(args.val_dump))
    q_meta, t_meta, qids = tm.build_meta("val", args.data_dir)
    assert list(d["qid"]) == qids
    reviews, _ = sl.split_queries("val", train, test)
    known = sl.labeled_items("val", train, item_index, d)
    cat = sl.category_features("val", catalog, train, item_index, reviews, known)
    idx, F = features(d, reviews, cat, lex, K)
    if args.splade_cat:
        F = add_splade(F, idx, args.splade_val, args.splade_cat)
    for path in args.colbert_val:
        F = add_score(F, np.load(path)[:, :K])
    if args.year_feature:
        years = product_years("val", catalog, train, item_index)
        if args.year_actual:
            years = actual_years("val", train, item_index, years)
        F = add_years(F, idx, reviews, years)
        if args.year_range:
            F = add_year_range(F, idx, reviews, years)
    gold, mask = d["gold"], d["mask"].astype(bool)
    print(f"gold in top-{K} dense: {np.mean((idx == gold[:, None]).any(1)):.4f}", flush=True)

    # cross-fitted ranker scores for every validation query (ranker trained on untwinned queries only)
    folds = np.arange(len(idx)) % 5
    np.random.RandomState(sl.SEED).shuffle(folds)
    s = np.zeros(idx.shape)
    for f in range(5):
        ms = fit_avg(idx, F, gold, np.flatnonzero((folds != f) & ~mask), args.seeds)
        te = np.flatnonzero(folds == f)
        s[te] = predict_avg(ms, F[te])
    s = zscore(s)
    if args.save_scores:
        np.save(args.save_scores, s)
    dense_only = np.take_along_axis(idx, np.argsort(-s, 1, kind="stable"), 1)
    print("content ranker alone R@10 all/twinned/untwinned",
          [round(float(x), 5) for x in tm.recall(dense_only, gold, mask)])
    best = None
    for lam in args.lams:
        dv = fold_in(d, s, lam, K)
        r = tm.recall(tm.final_rank(*tm.twin_scores(dv, q_meta, t_meta, 0.2, 0.02, args.gammas)), gold, mask)
        print(f"lam {lam}: final R@10 all/twinned/untwinned", [round(float(x), 5) for x in r], flush=True)
        if best is None or r[0] > best[1]:
            best = (lam, r[0])
    lam = best[0]
    print(f"best lam {lam}", flush=True)
    if args.out_val:
        np.savez(args.out_val, **fold_in(d, s, lam, K))

    if args.test_dumps:
        models = fit_avg(idx, F, gold, np.flatnonzero(~mask), args.seeds)
        reviews, _ = sl.split_queries("test", train, test)
        known = sl.labeled_items("test", train, item_index, None)
        cat = sl.category_features("test", catalog, train, item_index, reviews, known)
        test_years = product_years("test", catalog, train, item_index) if args.year_feature else None
        if args.year_feature and args.year_actual:
            test_years = actual_years("test", train, item_index, test_years)
        assert len(args.colbert_test) == len(args.colbert_val) * len(args.test_dumps)
        for n, (path, out) in enumerate(zip(args.test_dumps, args.out_test)):
            dt = dict(np.load(path))
            ti, TF = features(dt, reviews, cat, lex, K)
            if args.splade_cat:
                TF = add_splade(TF, ti, args.splade_test, args.splade_cat)
            for m in range(len(args.colbert_val)):
                TF = add_score(TF, np.load(args.colbert_test[m * len(args.test_dumps) + n])[:, :K])
            if args.year_feature:
                TF = add_years(TF, ti, reviews, test_years)
                if args.year_range:
                    TF = add_year_range(TF, ti, reviews, test_years)
            st = zscore(predict_avg(models, TF))
            if args.test_scores:
                np.save(args.test_scores[n], st.astype(np.float32))
            np.savez(out, **fold_in(dt, st, lam, K))
            print(f"Saved {out} (lam {lam})", flush=True)


if __name__ == "__main__":
    main()
