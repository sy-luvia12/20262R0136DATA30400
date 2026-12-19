"""Merge several candidate files into one (old candidates first) so local_ce_fill.py can score
all new pairs in one run.

    python experiments/ce_union.py old_ret.npz union_ret.npz new_ret1.npz new_ret2.npz ...
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1] / "src"))  # shared modules live in src/
import numpy as np, sys
old = np.load(sys.argv[1]); oi = old["eval_idx"][:, :30]
news = [np.load(f)["eval_idx"][:, :30] for f in sys.argv[3:]]
rows = []
for q in range(len(oi)):
    r = list(oi[q]); seen = set(r)
    for n in news:
        for x in n[q]:
            if x not in seen: seen.add(x); r.append(x)
    rows.append(r)
W = max(map(len, rows)); print("width", W, "new pairs", sum(len(r)-30 for r in rows))
out = np.array([r + [r[0]]*(W-len(r)) for r in rows], dtype=np.int32)
np.savez(sys.argv[2], eval_idx=out, eval_score=np.zeros(out.shape, np.float32), eval_qid=old["eval_qid"])
