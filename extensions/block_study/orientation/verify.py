"""Independent checks of scaling, regularization, quota reranking and final selector metrics."""
import csv,gzip,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from selector import fit, rank, MODELS, M_NAMES

HERE=Path(__file__).resolve().parent
r=np.random.default_rng(9);x=r.normal(size=(260,6));y=r.integers(0,2,len(x));w=r.integers(1,5,len(x))
beta,mean,sd=fit(x,y,w)
m=LogisticRegression(C=1,solver="lbfgs",tol=1e-12,max_iter=1000)
m.fit((x-mean)/sd,y,sample_weight=w)
np.testing.assert_allclose(beta,np.r_[m.intercept_,m.coef_[0]],atol=5e-6)
order=np.argsort(r.normal(size=len(w)),kind="stable")
ix,ww=rank(order,w,121)
np.testing.assert_array_equal(np.repeat(ix,ww),np.repeat(order,w[order])[:121])
for model in MODELS:
    path=HERE/"results"/f"selector_{model}.json"
    if not path.exists():continue
    a=json.loads(path.read_text())
    with gzip.open(HERE/"results"/f"selector_test_{model}.csv.gz","rt") as f:rows=list(csv.DictReader(f))
    assert len(set(b["source_id"] for b in rows))==len(rows)==10800
    pred,c,s=(np.array([int(z[k]) for z in rows],bool) for k in ("chose_square","continue_correct","square_correct"))
    np.testing.assert_array_equal(pred,[float(row["square_probability"])>.5 for row in rows])
    values=[int(z.sum()) for z in (c,s,np.where(pred,s,c),c|s)]
    out=a["point"]
    assert values==[out[k] for k in M_NAMES[5:9]]
    t0,t1,used,oracle=values;strong=max(t0,t1)
    assert abs(100*(used-strong)/(oracle-strong)-out["oracle_fraction_stronger_pct"])<1e-12
    arr=np.load(HERE/"results"/f"selector_draws_{model}.npz")
    np.testing.assert_array_equal(arr["draws"].shape,(2000,len(M_NAMES)))
    for j,k in enumerate(M_NAMES):np.testing.assert_allclose(a["bootstrap"]["intervals"][k],np.quantile(arr["draws"][:,j],[.025,.975]))
print("Verified logistic optimizer, quota multiplicities and available model results.")