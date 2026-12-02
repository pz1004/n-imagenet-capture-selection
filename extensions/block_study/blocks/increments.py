"""Paired 20 ms minus 11.442 ms increment for interpreting the frozen length gate.

Specified before the 20-ms outcomes were available. Both source-level policies use
the same source cohort and the same class multiplicities, with each quota reranked
independently at its own block duration. Does not affect the gate.
"""
from config import *
rr=csvrows(RESULT/'robustness.csv')
time30=json.loads((RESULT/'gate.json').read_text())['time30_us'];out=[]
for model in MODELS:
    bs=np.load(RESULT/f'draws_time20000_{model}.npy')-np.load(RESULT/f'draws_time{time30}_{model}.npy')
    for i,(alloc,rule) in enumerate((a,r) for a in ('directed','random') for r in ('replacement','averaging')):
        vals={int(r['budget']):float(r['point_pp']) for r in rr if (r['model'],r['window'],r['allocation'],r['rule'])==(model,'time',alloc,rule)}
        lo,hi=np.percentile(bs[:,i],[2.5,97.5])
        out.append(dict(model=model,allocation=alloc,rule=rule,increment_pp=vals[20000]-vals[time30],whole_lo=lo,whole_hi=hi))
with (RESULT/'time_increment.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
