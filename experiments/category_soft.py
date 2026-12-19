"""Soft (calibrated) category probabilities for every catalog product (experiment 29b). Usage: python category_soft.py WORKDIR
(WORKDIR holds cats.json from category_prior.py runs; writes item_prob.npy)."""
import sys,json; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from dense_retrieval import product_passage
S=sys.argv[1]
tr=json.load(open('data/train_gold.json')); cat=json.load(open('data/catalog.json')); byid={p['item_id']:p for p in cat}
cats=json.load(open(f'{S}/cats.json')); ci={c:k for k,c in enumerate(cats)}
y=np.array([ci[q['category_path']] for q in tr]); lab=dict(zip((q['item_id'] for q in tr),y))
vp=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=200000,sublinear_tf=True,dtype=np.float32)
X=vp.fit_transform([product_passage(byid[q['item_id']]) for q in tr])
perm=np.random.RandomState(0).permutation(len(y)); ho,tr_=perm[:4000],perm[4000:]
dh=LinearSVC().fit(X[tr_],y[tr_]).decision_function(X[ho])
def sm(d,t):
    z=d*t; z-=z.max(1,keepdims=True); p=np.exp(z); return p/p.sum(1,keepdims=True)
best=min(((-np.log(sm(dh,t)[np.arange(len(ho)),y[ho]]+1e-12).mean(),t) for t in (1,2,3,4,6,8,10,12,15,20)))
print("best temp",best)
T=best[1]
D=LinearSVC().fit(X,y).decision_function(vp.transform([product_passage(p) for p in cat]))
P=sm(D,T).astype(np.float32)
for k,p in enumerate(cat):
    if p['item_id'] in lab: P[k]=0; P[k,lab[p['item_id']]]=1
np.save(f'{S}/item_prob.npy',P); print("saved",P.shape, "mean max prob unlabeled", P.max(1).mean())
