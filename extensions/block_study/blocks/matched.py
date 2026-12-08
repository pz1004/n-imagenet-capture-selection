"""Prespecified supplemental complete-case interpretation of the 60k stress test."""
from summarize import *
result=[]
for m in MODELS:
    rr,_=ordered(csvrows(RESULT/f'decisions_events60000_{m}.csv.gz'))
    def v(f,d=int):return np.array([d(r[f]) for r in rr])
    rank=np.lexsort((ids,v('first_msp',float)))
    both=(v('continue_complete')*v('square_complete')).astype(bool)
    diffs=np.column_stack([(v('square_'+rule)==y).astype(int)-(v('continue_'+rule)==y) for rule in RULES])
    diffs=diffs*both[:,None]
    n=int(both.sum()); nr=int(both[rank[:K]].sum())
    assert n>0 and nr>0
    point=diffs[rank[:K]].sum(0)*100/n
    rng=np.random.default_rng(SEED); draws=[]
    for t in range(0,2000,20):
        w=np.stack([np.bincount(rng.integers(900,size=900),minlength=900) for _ in range(20)])
        counts=w[:,y[rank]-100];q=np.minimum(counts,np.maximum(K-np.cumsum(counts,axis=1)+counts,0))
        denom=w@both.reshape(900,40).sum(1)
        assert (q.sum(1)==K).all() and np.all(denom>0)
        draws.extend((q@diffs[rank])*100/denom[:,None])
    np.save(RESULT/f'matched_60000_draws_{m}.npy',draws)
    for j,rule in enumerate(RULES):
        lo,hi=np.percentile(np.array(draws)[:,j],[2.5,97.5])
        result.append(dict(model=m,rule=rule,n_paired=n,n_requested=nr,requested_fraction=nr/n,contrast_pp=point[j],whole_lo=lo,whole_hi=hi))
with (RESULT/'matched_60000.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=result[0]);w.writeheader();w.writerows(result)
