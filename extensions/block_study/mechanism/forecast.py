"""Forecast error after labeling nested hash-selected portions of the directed calibration requests."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
ROOT=HERE.parents[2]/"extensions/reference_adaptation/results"
SIZES=[338,675,1013,1350]
SEED=2026113002  # same whole-class sequence as the archived paired calibration/test forecasts
N_DRAW=2000
MODELS=["R34-Hist","Adapted R34-Hist","CNX-DiST"]
STATES=["released",*[f"seed{i}" for i in range(1,6)],"convnext"]
ACTIONS=["horizontal","square"]

def make_one(df):
    score=df.first_msp.to_numpy()
    rank=np.argsort(score,kind="stable")
    assert set(np.where(df.requested.to_numpy()==1)[0])==set(rank[:1350])
    differences=np.stack([df[a+"_if_requested_correct"].to_numpy()-df.continue_if_requested_correct.to_numpy() for a in ACTIONS],axis=1).astype(np.int16)
    priority=sorted(range(len(df)),key=lambda i:hashlib.sha256(("label-budget-v1/"+df.source_id.iloc[i]).encode()).digest())
    np.testing.assert_array_equal(df.label.to_numpy(),np.repeat(np.arange(100,1000),5))
    return rank,np.array(priority),differences

def forecast(states,counts):
    # The bootstrap sample is a multiset: duplicated rows can straddle the exact quota boundary.
    res=[]
    for rank,priority,delta in states:
        scored=counts[rank]
        end=np.cumsum(scored,dtype=np.int32)
        take=np.clip(1350-(end-scored),0,scored)
        requests=np.empty_like(take)
        requests[rank]=take
        available=requests[priority]
        lo=np.cumsum(available,dtype=np.int32)-available
        nested=np.clip(np.asarray(SIZES)[:,None]-lo,0,available)
        np.testing.assert_array_equal(nested.sum(1),SIZES)
        raw=nested@delta[priority]
        res.append(raw*(30/np.asarray(SIZES)[:,None]))
    res=np.stack(res)
    return np.stack([res[0],res[1:6].mean(axis=0),res[6]])

def main():
    data=[pd.read_csv(ROOT/f/"policy_decisions.csv.gz") for f in ["histogram","convnext"]]
    states=[make_one(data[int(s=="convnext")].query("state==@s").reset_index(drop=True)) for s in STATES]
    policy_test=[]
    details=[]
    for folder,indices in [(ROOT/"histogram",[0,6]),(ROOT/"convnext",[0])]:
        axes=json.loads((folder/"axes.json").read_text())
        selected=[axes["state"][i] for i in indices]
        archive=np.load(folder/"whole_class.npy")
        for i,s in zip(indices,selected):
            truth=json.loads((folder/"paired.json").read_text())[s]
            metrics=("directed","cal_directed","directed_error","uniform_error","cal_uniform")
            a=np.stack([archive[:,i,axes["metric"].index(m)] for m in metrics],axis=1)
            point=np.array([[truth[act][m]["estimate"] for act in ACTIONS] for m in metrics])
            policy_test.append((point,a))
            for k,action in enumerate(ACTIONS):
                details.append(dict(model={"released":MODELS[0],"adapted_mean":MODELS[1],"convnext":MODELS[2]}[s],follow=action,directed_forecast=point[1,k],random_forecast=point[4,k],test_directed=point[0,k],
                                    directed_error=point[2,k],random_error=point[3,k],directed_lo=truth[action]["directed_error"]["whole_class_ci95"][0],directed_hi=truth[action]["directed_error"]["whole_class_ci95"][1]))
    points=np.stack([t[0] for t in policy_test])
    draws=np.stack([t[1] for t in policy_test],axis=1)
    cal=forecast(states,np.ones(4500,np.int32))
    np.testing.assert_allclose(cal[:,-1,:],points[:,1,:],atol=1e-12)
    rng=np.random.default_rng(SEED)
    estimate=np.empty((N_DRAW,3,4,2))
    for i in range(N_DRAW):
        counts=np.repeat(np.bincount(rng.integers(900,size=900),minlength=900),5)
        estimate[i]=forecast(states,counts)
    np.testing.assert_allclose(estimate[:,:,-1,:],draws[:,:,1,:],atol=1e-12)
    error=estimate-draws[:,:,0,None,:]
    np.testing.assert_allclose(error[:,:,-1,:],draws[:,:,2,:],atol=1e-12)
    rows=[]
    for i,m in enumerate(MODELS):
        for j,n in enumerate(SIZES):
            for k,a in enumerate(ACTIONS):
                low,high=np.percentile(error[:,i,j,k],[2.5,97.5])
                fl,fh=np.percentile(estimate[:,i,j,k],[2.5,97.5])
                rows.append(dict(model=m,follow=a,labeled_requests=n,forecast=cal[i,j,k],test=points[i,0,k],error=cal[i,j,k]-points[i,0,k],
                                 error_lo=low,error_hi=high,error_width=high-low,forecast_lo=fl,forecast_hi=fh))
    pd.DataFrame(rows).to_csv(OUT/"label_budget.csv",index=False)
    pd.DataFrame(details).to_csv(OUT/"forecast_main.csv",index=False)
    np.savez_compressed(OUT/"label_budget_draws.npz",paired_error=error,forecast=estimate,sizes=SIZES,seed=SEED)
    print("Reproduced all six full-budget forecasts and 12,000 archived whole-class forecast/error pairs.")

if __name__=="__main__":
    main()
