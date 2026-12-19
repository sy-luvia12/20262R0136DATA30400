"""Category prior variants on the saved final scores (tune_meta.py --scores-out), experiment 29b.
Usage: python category_variants.py WORKDIR (needs fin9_scores.npz, item_cat.npy, item_prob.npy, cats.json)."""
import sys,json,csv; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from pathlib import Path
import tune_meta as tm
S=sys.argv[1]
f=np.load(f'{S}/fin9_scores.npz'); i,s,qids=f['idx'],f['score'],list(f['qid'])
ic=np.load(f'{S}/item_cat.npy'); P=np.load(f'{S}/item_prob.npy')
tr=json.load(open('data/train_gold.json')); cats=json.load(open(f'{S}/cats.json')); ci={c:k for k,c in enumerate(cats)}
quota=np.bincount([ci[q['category_path']] for q in tr],minlength=500)
target=len(qids)/500
ids=[x['item_id'] for x in json.load(open('data/catalog.json'))]
def write(r,name):
    with open(f'outputs/{name}.csv','w',newline='') as fh:
        w=csv.writer(fh); w.writerow(['query_id']+[f'item_id_{k}' for k in range(1,11)])
        for q,row in zip(qids,r): w.writerow([q]+[ids[j] for j in row[:10]])
base=tm.final_rank(i,s)
ref=None
def report(r,name,write_it=True):
    global ref
    n=np.bincount(ic[r[:,0]],minlength=500)
    d4='' if ref is None else f" vs hard4: top1 {(r[:,0]!=ref[:,0]).mean():.2%}"
    print(f"{name}: top1 changed {(r[:,0]!=base[:,0]).mean():.2%}{d4}; per-cat top1 by quota", [round(n[quota==g].mean(),1) for g in (20,35,190)], flush=True)
    if write_it: write(r,name)
# hard counts (as submitted)
n_hard=np.bincount(ic[base[:,0]],minlength=500).astype(float)
lw_hard=np.log((target+5)/(n_hard+5))
ref=tm.final_rank(i,s+4*0.02*lw_hard[ic][i]); report(ref,'chk_hard4',False)
for a in (3,5,6): report(tm.final_rank(i,s+a*0.02*lw_hard[ic][i]),f'v10_hard{a}')
# soft: counts from soft category of top-1, bias = log sum_c P[j,c] w_c
n_soft=P[base[:,0]].sum(0)
w=(target+5)/(n_soft+5)
for a in (4,6):
    b=np.log(P@ (w**a))  # mixture of prior ratios, alpha inside
    report(tm.final_rank(i,s+0.02*b[i]),f'v10_soft{a}')
# expected counts from row softmax over candidates
prob=np.exp(tm.log_softmax_rows(tm.final_scores(i,s)))
n_exp=np.zeros(500)
for k in range(i.shape[1]): n_exp+=(prob[:,k:k+1]*P[i[:,k]]).sum(0)
w=(target+5)/(n_exp+5)
print("expected counts by quota",[round(n_exp[quota==g].mean(),1) for g in (20,35,190)])
for a in (4,6):
    b=np.log(P@(w**a)); report(tm.final_rank(i,s+0.02*b[i]),f'v10_exp{a}')
