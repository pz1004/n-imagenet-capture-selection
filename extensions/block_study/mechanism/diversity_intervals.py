"""Paired whole-class intervals for the specified square–continuation Yule Q differences."""
from pathlib import Path
import numpy as np
import pandas as pd
from measures import HERE,OUT,START,MODELS,metadata
from forecast import SEED,N_DRAW

def q(count):
    a,b,c,d=count.T
    return (a*d-b*c)/(a*d+b*c)

def evaluate(cells,weights):
    out=[]
    for rank,values in cells:
        count=weights[rank]
        low=np.cumsum(count,dtype=np.int32)-count
        w=np.minimum(count,np.maximum(0,10800-low))
        for measure in (values.T@w,values.T@count):
            cells4=measure.reshape(4,4).astype(np.float64)
            diffs=q(cells4).reshape(2,2)
            out.extend(diffs[:,1]-diffs[:,0])
    return np.asarray(out)
def main():
    cells,keys=[],[]
    for model,state in MODELS.items():
        df=pd.read_csv(START/f"results/decisions_{state}.csv.gz")
        ids=df.source_id.to_numpy(); y=df.label.to_numpy()
        meta,_=metadata(ids)
        for start in ("vertical","horizontal"):
            score=df[start+"_msp"].to_numpy()
            rank=np.argsort(score,kind="stable") if start=="vertical" and state!="eventclip" else np.lexsort((ids,score))
            assert set(rank[:10800])==set(np.where(df[start+"_requested"].to_numpy())[0])
            cond1=((meta[start].stop-meta[start].start)==30_000).to_numpy()
            first=df[start+"_first_class"].to_numpy()==y
            mat=[]
            for matched in (False,True):
                for follow in (start,"square"):
                    valid=cond1 & df[f"{start}_{follow}_complete"].to_numpy(bool)
                    if matched:
                        valid &= df[f"{start}_{start}_complete"].to_numpy(bool) & df[start+"_square_complete"].to_numpy(bool)
                    other=df[f"{start}_{follow}_replacement"].to_numpy()==y
                    for category in (first & other,first & ~other,~first & other,~first & ~other):
                        mat.append((category & valid)[rank])
            cells.append((rank,np.stack(mat,axis=1).astype(np.float32)))
            keys.extend([(model,start,group,source) for group in ("directed","all") for source in ("path_complete","matched_complete")])
    # Count products are exact integers below 36,000, equally representable as float32.
    point=evaluate(cells,np.ones(36000,dtype=np.float32))
    rng=np.random.default_rng(SEED)
    draws=np.empty((N_DRAW,len(keys)))
    for i in range(N_DRAW):
        weights=np.repeat(np.bincount(rng.integers(900,size=900),minlength=900),40).astype(np.float32)
        draws[i]=evaluate(cells,weights)
    rows=[]
    for j,(m,s,group,source) in enumerate(keys):
        data=pd.read_csv(OUT/(source+"_q.csv"))
        row=data.query("model==@m and start==@s and population==@group").iloc[0]
        np.testing.assert_allclose(row.square_minus_continue,point[j],atol=1e-12)
        low,high=np.percentile(draws[:,j],[2.5,97.5])
        rows.append(dict(model=m,start=s,population=group,complete=source,square_minus_continue_q=point[j],whole_lo=low,whole_hi=high))
    pd.DataFrame(rows).to_csv(OUT/"diversity_intervals.csv",index=False)
    np.savez_compressed(OUT/"diversity_draws.npz",q_difference=draws,seed=SEED)
    print("Verified all 24 path-complete and matched-complete Q differences.")
if __name__=="__main__":
    main()
