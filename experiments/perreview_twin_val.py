"""Validation check: per-review twin evidence (mean pairwise review cosine, "pairmean").

For every query and each of its top-512 labeled review sets in the r5 twin dump, average the
cosine between the query's 3 reviews and the labeled set's reviews, mix it into the set cosine
as (cos + a*pairmean)/(1+a), and write dumps that tune_meta.py scores as usual.
Needs local_embed.py outputs r5_val_reviews.npy and r5_train_reviews.npy.

    python perreview_twin_val.py OUTDIR
    python tune_meta.py val --dump OUTDIR/r5_pm2.npz --gammas 4 4 4 0 0 --temp 0.01 --beta 0.3
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1] / "src"))  # shared modules live in src/
import random, sys, numpy as np, torch
import dense_retrieval as dr, pipeline as pl
from pathlib import Path
E=Path.home()/'bda_artifacts/emb'; out=sys.argv[1]
cat,train,test=pl.load_data(Path('data')); tr,val,_=pl.split_queries(train,test,'val')
tw=sorted(random.Random(dr.SEED).sample(range(len(val)),len(val)//2))
d=np.load(Path.home()/'bda_artifacts/dumps/val_r5_twdump_val.npz')
R=torch.from_numpy(np.load(E/'r5_val_reviews.npy')).float().view(len(val),5,-1)
TR=torch.from_numpy(np.load(E/'r5_train_reviews.npy')).float().view(len(tr),5,-1)
L=torch.zeros(len(tr)+len(tw),5,R.shape[-1]); Lm=torch.zeros(len(tr)+len(tw),5,dtype=torch.bool)
L[:len(tr)]=TR; Lm[:len(tr)]=True
for j,n in enumerate(tw): L[len(tr)+j,:2]=R[n,3:5]; Lm[len(tr)+j,:2]=True
ti=torch.from_numpy(d['tw_idx']).long(); tc=torch.from_numpy(d['tw_cos'])
pm=torch.zeros_like(tc)
for b in range(0,len(val),200):
    Q=R[b:b+200,:3]; Lc=L[ti[b:b+200]]; Lmc=Lm[ti[b:b+200]]
    sim=torch.einsum('nqd,nkrd->nkqr',Q,Lc).masked_fill(~Lmc[:,:,None,:],float('nan'))
    pm[b:b+200]=sim.flatten(2).nanmean(2)
np.save(f'{out}/pm_val.npy',pm.numpy())
for a in (0.5,1,2):
    sc=(tc+a*pm)/(1+a); o=sc.argsort(1,descending=True)
    np.savez(f'{out}/r5_pm{a}.npz', **{k:d[k] for k in d.files if k not in ('tw_idx','tw_cos')},
             tw_idx=torch.gather(ti,1,o).numpy().astype(np.int32), tw_cos=torch.gather(sc,1,o).numpy())
print('done')
