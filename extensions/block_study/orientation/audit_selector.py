"""Reproduce first fitted action model and 20 reranked class replicates using explicit rows."""
from pathlib import Path
import csv,gzip,json
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from selector import load_data, MODELS, M_NAMES, HERE, OUT
with gzip.open(HERE.parent/"blocks/results/orientation_vertical.csv.gz","rt") as f:
    meta={(u["split"],u["source_id"]):u for u in csv.DictReader(f) if u["action"]=="vertical" and int(u["budget"])==30000}
def rows(data,classes,count):
    ids,x,order,c,s=data
    per=len(ids)//900
    idx=(classes[:,None]*per+np.arange(per)).ravel()
    sortkey=np.empty(len(ids),int);sortkey[order]=np.arange(len(ids))
    return idx[np.argsort(sortkey[idx],kind="stable")[:count]]
rng=np.random.default_rng(2026113002)
d=[np.arange(900)]+[rng.integers(900,size=900) for k in range(20)]
receipt={}
with threadpool_limits(1):
    for model in MODELS:
        p=load_data(model,"policy",meta);t=load_data(model,"test",meta)
        outputs=np.load(OUT/f"selector_draws_{model}.npz"); draws=np.vstack([outputs['point'],outputs['draws']])
        for j,classes in enumerate(d):
            ci=rows(p,classes,1350);ti=rows(t,classes,10800)
            use=ci[p[3][ci]!=p[4][ci]]
            scaler=StandardScaler().fit(p[1][use])
            fit=LogisticRegression(C=1,solver='lbfgs',max_iter=1500,tol=1e-13).fit(scaler.transform(p[1][use]),p[4][use])
            act=fit.decision_function(scaler.transform(t[1][ti]))>0
            cor=np.where(act,t[4][ti],t[3][ti])
            stats=[act.sum(),t[3][ti].sum(),t[4][ti].sum(),cor.sum(),(t[3][ti]|t[4][ti]).sum()]
            np.testing.assert_array_equal(stats,draws[j,4:9])
        receipt[model]={"reconstructed_draws":21,"reconstructed_counts_per_draw":5}
print(json.dumps(receipt,indent=2))
(OUT/'selector_verification.json').write_text(json.dumps(receipt,indent=2)+'\n')