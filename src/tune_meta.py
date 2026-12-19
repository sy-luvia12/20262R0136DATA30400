"""CPU tuning of review-metadata penalties for twin matching (no GPU needed).

Input: similarity dumps written by "pipeline.py twin --twin-dump" (top-512 labeled review sets
and top-K products per query, with cosine scores). The twin evidence for a query is

    softmax_t( cos(q, t) / temp - sum_f gamma_f * |meta_f(q) - meta_f(t)| ) * beta

added to each labeled set's product. meta_f are per-review-set means of review time, log helpful
votes, verified-purchase share, log review length and rating; reviews of one product agree on
them (half-split correlations 0.92, 0.86, 0.69, 0.60, 0.34 on the training sets).

  python src/tune_meta.py val  --dump work/val/r5_twdump_val.npz            # grid search, prints R@10
  python src/tune_meta.py test --dump work/full/r5_twdump_test.npz --gammas ... --output out.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

SEED = 42
FEATURES = ("year", "votes", "verified", "length", "rating")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def make_split(train, fraction, seed):  # same as dense_retrieval.make_split
    indices = list(range(len(train)))
    random.Random(seed).shuffle(indices)
    n_valid = max(1, int(len(indices) * fraction))
    return indices[n_valid:], indices[:n_valid]


def meta(reviews):
    return np.array([
        np.mean([r["timestamp"] for r in reviews]) / 1000 / 86400 / 365.25,
        np.mean([np.log1p(r["helpful_vote"]) for r in reviews]),
        np.mean([float(r["verified_purchase"]) for r in reviews]),
        np.mean([np.log1p(len(r["text"] or "")) for r in reviews]),
        np.mean([r["rating"] for r in reviews]),
    ])


def build_meta(mode, data_dir: Path):
    """Metadata in the same order as the queries and labeled sets inside pipeline.twin."""
    train = load_json(data_dir / "train_gold.json")
    if mode == "test":
        test = load_json(data_dir / "test_queries.json")
        return (np.array([meta(q["reviews"]) for q in test]),
                np.array([meta(q["reviews"]) for q in train]), [q["query_id"] for q in test])
    train_idx, valid_idx = make_split(train, 0.2, SEED)
    eval_q = [train[i] for i in valid_idx]
    twinned = set(random.Random(SEED).sample(range(len(eval_q)), len(eval_q) // 2))
    q_meta = np.array([meta(q["reviews"][:3]) for q in eval_q])
    t_meta = [meta(train[i]["reviews"]) for i in train_idx]
    t_meta += [meta(eval_q[n]["reviews"][3:5]) for n in sorted(twinned)]
    return q_meta, np.array(t_meta), [q["query_id"] for q in eval_q]


def twin_scores(d, q_meta, t_meta, beta, temp, gammas, col_w=0.0):
    """Product scores over the union of top-K products and twin products, as (idx, score)."""
    logits = d["tw_cos"].astype(np.float64) / temp
    diff = np.abs(q_meta[:, None, :] - t_meta[d["tw_idx"]])  # (Q, 512, F)
    logits -= diff @ np.asarray(gammas, dtype=np.float64)
    if col_w > 0:  # dual softmax: a labeled review set that fits another query better counts less here
        logits = logits + col_w * column_normalise(d["tw_idx"], logits, 1.0)
    logits -= logits.max(1, keepdims=True)
    prob = np.exp(logits)
    prob /= prob.sum(1, keepdims=True)
    tw_item = d["item_of_t"][d["tw_idx"]]
    p_idx, p_s = d["p_idx"], d["p_score"].astype(np.float64)
    floor = p_s[:, -1:]  # products outside the dumped top-K: use the K-th cosine as their base
    idx = np.concatenate([p_idx, tw_item], 1)
    base = np.concatenate([p_s, np.repeat(floor, tw_item.shape[1], 1)], 1)
    add = np.concatenate([np.zeros_like(p_s), prob * beta], 1)
    out_i, out_s = [], []
    for q in range(len(idx)):  # merge duplicates: base = max, twin mass summed
        u, inv = np.unique(idx[q], return_inverse=True)
        b = np.full(len(u), -np.inf); np.maximum.at(b, inv, base[q])
        a = np.zeros(len(u)); np.add.at(a, inv, add[q])
        s = b + a
        top = np.argsort(-s, kind="stable")[:100]
        out_i.append(u[top]); out_s.append(s[top])
    return np.array(out_i), np.array(out_s)


def absent_twin_penalty(d, idx, s, delta, top_m):
    """Subtract delta from labeled products whose own labeled review set is not among the query's
    top_m most similar labeled sets: if such a product were the answer, its set should look like the
    query (each labeled product has exactly one labeled review set)."""
    if delta <= 0:
        return s
    labeled = np.zeros(int(max(idx.max(), d["item_of_t"].max())) + 1, dtype=bool)
    labeled[d["item_of_t"]] = True
    tw_item = d["item_of_t"][d["tw_idx"][:, :top_m]]
    s = s.copy()
    for q in range(len(idx)):
        near = set(tw_item[q].tolist())
        for k, j in enumerate(idx[q].tolist()):
            if labeled[j] and j not in near:
                s[q, k] -= delta
    return s


def late_absent(item_of_t, twin_lists, idx, s, delta, top_m):
    """absent_twin_penalty on the final candidates: a labeled product is near if its labeled set is
    among the top_m twins of any dump (test twins compare 5 reviews with 5, so the answer's own set
    is almost always near the top)."""
    labeled = np.zeros(int(max(idx.max(), item_of_t.max())) + 1, dtype=bool)
    labeled[item_of_t] = True
    near = np.zeros_like(labeled)
    s = s.copy()
    for q in range(len(idx)):
        near[:] = False
        for tw in twin_lists:
            near[item_of_t[tw[q, :top_m]]] = True
        far = labeled[idx[q]] & ~near[idx[q]]
        s[q, far] -= delta
    return s


def blend(a, b, w):
    """(1-w)*a + w*b over the union of two candidate lists; a product missing from one list
    gets that list's lowest score for the query."""
    (ia, sa), (ib, sb) = a, b
    out_i, out_s = [], []
    for q in range(len(ia)):
        da = dict(zip(ia[q].tolist(), sa[q].tolist())); db = dict(zip(ib[q].tolist(), sb[q].tolist()))
        lo_a, lo_b = sa[q].min(), sb[q].min()
        u = np.array(sorted(set(da) | set(db)))
        s = np.array([(1 - w) * da.get(j, lo_a) + w * db.get(j, lo_b) for j in u.tolist()])
        top = np.argsort(-s, kind="stable")[:100]
        out_i.append(u[top]); out_s.append(s[top])
    return np.array(out_i), np.array(out_s)


def column_normalise(idx, s, tau):
    s = s / tau
    flat_i, flat_s = idx.ravel(), s.ravel()
    n = idx.max() + 1
    col_max = np.full(n, -np.inf); np.maximum.at(col_max, flat_i, flat_s)
    col_sum = np.zeros(n); np.add.at(col_sum, flat_i, np.exp(flat_s - col_max[flat_i]))
    return (flat_s - col_max[flat_i] - np.log(col_sum[flat_i])).reshape(idx.shape)


def log_softmax_rows(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def final_scores(idx, s, row_t=0.02, col_tau=0.05, col_w=1.0):
    score = log_softmax_rows(s / row_t)
    if col_tau > 0:
        score = score + col_w * column_normalise(idx, s, col_tau)
    return score


def final_rank(idx, s, row_t=0.02, col_tau=0.05, col_w=1.0):
    order = np.argsort(-final_scores(idx, s, row_t, col_tau, col_w), 1, kind="stable")
    return np.take_along_axis(idx, order, 1)


def pseudo_labels(qids, idx, score, threshold):
    """Confident, unclaimed top-1 products (same rule as pipeline.pseudo)."""
    prob = np.exp(log_softmax_rows(score))
    best = prob.argmax(1)
    conf = prob[np.arange(len(prob)), best]
    owner = {}
    for q in np.argsort(-conf, kind="stable"):
        item = int(idx[q, best[q]])
        if conf[q] >= threshold and item not in owner:
            owner[item] = int(q)
    return {qids[q]: item for item, q in owner.items()}


def recall(ranked, gold, mask=None):
    hit = (ranked[:, :10] == gold[:, None]).any(1)
    return hit.mean(), (hit[mask].mean() if mask is not None else None), (hit[~mask].mean() if mask is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("val", "test"))
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--beta", type=float, default=0.2)
    ap.add_argument("--temp", type=float, default=0.02)
    ap.add_argument("--gammas", type=float, nargs=len(FEATURES), default=[4, 0, 0, 0, 0])
    ap.add_argument("--search", action="store_true", help="coordinate search over gammas (val)")
    ap.add_argument("--twin-col", type=float, default=0.0, help="weight of the twin column normalisation")
    ap.add_argument("--col-grid", action="store_true", help="validation grid over --twin-col")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--k", type=int, default=100, help="candidates per query kept for the final ranking")
    ap.add_argument("--ce-ret", type=Path, help="candidate file the cross-encoder scores belong to")
    ap.add_argument("--ce", type=Path, help="cross-encoder scores (pipeline.py rerank output)")
    ap.add_argument("--ce-weight", type=float, default=0.0)
    ap.add_argument("--pseudo-out", type=Path, help="write self-training labels for confident test queries")
    ap.add_argument("--pseudo-threshold", type=float, default=0.8)
    ap.add_argument("--dump2", type=Path, help="second model's dump to blend with (test mode)")
    ap.add_argument("--w2", type=float, default=0.5, help="weight of --dump2 in the blend")
    ap.add_argument("--dump3", type=Path, help="third model's dump, blended after --dump2 (test mode)")
    ap.add_argument("--w3", type=float, default=0.33, help="weight of --dump3 in the blend")
    ap.add_argument("--dump4", type=Path, help="fourth model's dump, blended after --dump3 (test mode)")
    ap.add_argument("--w4", type=float, default=0.25, help="weight of --dump4 in the blend")
    ap.add_argument("--dump5", type=Path, help="fifth model's dump, blended after --dump4 (test mode)")
    ap.add_argument("--w5", type=float, default=0.25, help="weight of --dump5 in the blend")
    ap.add_argument("--scores-out", type=Path, help="save final (idx, score) after the cross-encoder")
    ap.add_argument("--cat-bias", type=Path,
                    help=".npy with one additive score per catalog product (category prior correction)")
    ap.add_argument("--cat-alpha", type=float, nargs="*", default=[1.0],
                    help="multipliers for --cat-bias; one CSV per value (suffix _cat<alpha>)")
    ap.add_argument("--absent-delta", type=float, default=0.0,
                    help="penalty for labeled products whose labeled set is not near the query")
    ap.add_argument("--absent-top", type=int, default=50)
    ap.add_argument("--absent-grid", action="store_true")
    ap.add_argument("--late-absent", type=str, nargs="*", default=[], metavar="TOP:DELTA",
                    help="test only: after the cross-encoder, subtract DELTA from labeled products whose "
                         "labeled set is outside the top TOP twins of every dump; one output per setting "
                         "(suffix _lateTOP_DELTA)")
    ap.add_argument("--ret-out", type=Path, help="save the candidates as a pipeline.py candidate file (for rerank)")
    args = ap.parse_args()
    d = dict(np.load(args.dump))
    q_meta, t_meta, qids = build_meta(args.mode, args.data_dir)
    assert len(t_meta) == len(d["item_of_t"]) and len(q_meta) == len(d["qid"])
    assert list(d["qid"]) == qids
    if args.mode == "val":
        gold, mask = d["gold"], d["mask"].astype(bool)

        def ev(beta, temp, gammas, col=False):
            i, s = twin_scores(d, q_meta, t_meta, beta, temp, gammas)
            ranked = final_rank(i, s, col_tau=0.05 if col else 0) if col else i
            return recall(ranked, gold, mask)

        g = list(args.gammas)
        if args.absent_grid:  # validation is biased toward this penalty (held-out golds are never
            # training products), so only the sign and rough size are informative here
            i, s = twin_scores(d, q_meta, t_meta, args.beta, args.temp, g)
            for top_m in (20, 50, 200):
                for delta in (0, 0.005, 0.01, 0.02, 0.05):
                    r = recall(final_rank(i, absent_twin_penalty(d, i, s, delta, top_m)), gold, mask)
                    print("absent top", top_m, "delta", delta, [round(float(x), 5) for x in r], flush=True)
            return
        if args.col_grid:
            for cw in (0, 0.25, 0.5, 1.0):
                for beta in (0.2, 0.3):
                    i, s = twin_scores(d, q_meta, t_meta, beta, args.temp, g, cw)
                    print("twin_col", cw, "beta", beta, [round(float(x), 5) for x in recall(i, gold, mask)],
                          "with col norm", round(float(recall(final_rank(i, s), gold)[0]), 5), flush=True)
            return
        print("start", g, ev(args.beta, args.temp, g), flush=True)
        if args.search:
            steps = {0: [0, 2, 4, 6, 8, 12], 1: [0, 1, 2, 4, 8], 2: [0, 1, 2, 4, 8], 3: [0, 1, 2, 4, 8], 4: [0, 0.5, 1, 2, 4]}
            best = ev(args.beta, args.temp, g)[0]
            for _ in range(2):
                for f, vals in steps.items():
                    for v in vals:
                        trial = g.copy(); trial[f] = v
                        r = ev(args.beta, args.temp, trial)
                        print(FEATURES[f], v, [round(float(x), 5) for x in r], flush=True)
                        if r[0] > best:
                            best, g = r[0], trial
                print("best", g, best, flush=True)
            for beta in (0.15, 0.2, 0.3):
                for temp in (0.015, 0.02, 0.03):
                    print("beta", beta, "temp", temp, [round(float(x), 5) for x in ev(beta, temp, g)], flush=True)
        return
    i, s = twin_scores(d, q_meta, t_meta, args.beta, args.temp, args.gammas, args.twin_col)
    s = absent_twin_penalty(d, i, s, args.absent_delta, args.absent_top)
    if args.dump2:
        d2 = dict(np.load(args.dump2))
        assert list(d2["qid"]) == qids
        i2, s2 = twin_scores(d2, q_meta, t_meta, args.beta, args.temp, args.gammas, args.twin_col)
        s2 = absent_twin_penalty(d2, i2, s2, args.absent_delta, args.absent_top)
        i, s = blend((i, s), (i2, s2), args.w2)
    if args.dump3:
        d3 = dict(np.load(args.dump3))
        assert list(d3["qid"]) == qids
        i3, s3 = twin_scores(d3, q_meta, t_meta, args.beta, args.temp, args.gammas, args.twin_col)
        s3 = absent_twin_penalty(d3, i3, s3, args.absent_delta, args.absent_top)
        i, s = blend((i, s), (i3, s3), args.w3)
    if args.dump4:
        d4 = dict(np.load(args.dump4))
        assert list(d4["qid"]) == qids
        i4, s4 = twin_scores(d4, q_meta, t_meta, args.beta, args.temp, args.gammas, args.twin_col)
        s4 = absent_twin_penalty(d4, i4, s4, args.absent_delta, args.absent_top)
        i, s = blend((i, s), (i4, s4), args.w4)
    if args.dump5:
        d5 = dict(np.load(args.dump5))
        assert list(d5["qid"]) == qids
        i5, s5 = twin_scores(d5, q_meta, t_meta, args.beta, args.temp, args.gammas, args.twin_col)
        s5 = absent_twin_penalty(d5, i5, s5, args.absent_delta, args.absent_top)
        i, s = blend((i, s), (i5, s5), args.w5)
    i, s = i[:, :args.k], s[:, :args.k]
    if args.ret_out:
        np.savez(args.ret_out, eval_idx=i.astype(np.int32), eval_score=s.astype(np.float32), eval_qid=np.array(qids))
        print(f"Saved candidates to {args.ret_out}", flush=True)
    if args.ce_weight > 0:
        # reuse cross-encoder scores of earlier candidates: same (query, product) pairs keep their
        # score; pairs the cross-encoder never saw get that query's lowest score
        old_i = np.load(args.ce_ret)["eval_idx"]
        ce = np.load(args.ce)
        old_i = old_i[:, :ce.shape[1]]
        add = np.empty_like(s)
        missing = 0
        for q in range(len(i)):
            lookup = dict(zip(old_i[q].tolist(), ce[q].tolist()))
            low = float(ce[q].min())
            row = [lookup.get(int(j)) for j in i[q]]
            missing += sum(v is None for v in row)
            add[q] = [low if v is None else v for v in row]
        print(f"cross-encoder scores missing for {missing / i.size:.2%} of pairs", flush=True)
        s = s + args.ce_weight * 0.02 * add
    twin_lists = [d["tw_idx"]] + ([d2["tw_idx"]] if args.dump2 else []) + ([d3["tw_idx"]] if args.dump3 else []) \
        + ([d4["tw_idx"]] if args.dump4 else []) \
        + ([d5["tw_idx"]] if args.dump5 else [])
    for setting in args.late_absent:
        top_m, delta = setting.split(":")
        si = late_absent(d["item_of_t"], twin_lists, i, s, float(delta), int(top_m))
        write_csv(args, qids, final_rank(i, si), args.output.with_name(f"{args.output.stem}_late{top_m}_{delta}.csv"))
    if args.scores_out:  # final candidates and scores after the cross-encoder (for category_prior.py)
        np.savez(args.scores_out, idx=i.astype(np.int32), score=s.astype(np.float64), qid=np.array(qids))
    if args.cat_bias and len(args.cat_alpha) == 1:  # one alpha: the corrected ranking is the output
        s = s + args.cat_alpha[0] * np.load(args.cat_bias)[i]
    elif args.cat_bias:  # after the cross-encoder, before row/column normalisation; one CSV per alpha
        bias = np.load(args.cat_bias)
        base = final_rank(i, s)
        for a in args.cat_alpha:
            r = final_rank(i, s + a * bias[i])
            print(f"cat alpha {a}: top-1 changed {(r[:, 0] != base[:, 0]).mean():.2%}, "
                  f"top-10 slots changed/query {np.mean([10 - len(set(x[:10]) & set(y[:10])) for x, y in zip(r, base)]):.2f}",
                  flush=True)
            write_csv(args, qids, r, args.output.with_name(f"{args.output.stem}_cat{a}.csv"))
    ranked = final_rank(i, s)
    if args.pseudo_out:
        labels = pseudo_labels(qids, i, final_scores(i, s), args.pseudo_threshold)
        args.pseudo_out.write_text(json.dumps(labels))
        print(f"Pseudo-labels: {len(labels):,} of {len(qids):,} test queries (threshold {args.pseudo_threshold})")
    write_csv(args, qids, ranked, args.output)


def write_csv(args, qids, ranked, path):
    ids = [item["item_id"] for item in load_json(args.data_dir / "catalog.json")]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{r}" for r in range(1, 11)])
        for qid, row in zip(qids, ranked):
            w.writerow([qid] + [ids[j] for j in row[:10]])
    print(f"Saved {len(qids):,} rows to {path}", flush=True)


if __name__ == "__main__":
    main()
