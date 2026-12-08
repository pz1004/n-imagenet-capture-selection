"""Fit and rerank a calibration-only action selector; retain paired whole-class draws."""
import argparse, csv, gzip, json, os, sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
OUT=HERE/"results"
sys.path.insert(0,str(PROJECT/"extensions/calibrated_reference"))
MODELS=("R34-Hist","CNX-DiST","EventCLIP")
def read_rows(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt",newline="") as f:
        return list(csv.DictReader(f))
from threadpoolctl import threadpool_limits

F_NAMES=("msp","entropy_nats","top2_margin","span_ms","events_per_ms","oi")
M_NAMES=("n_requested","n_training_discordant","n_training_square_only","cal_chose_square","n_selected_square","correct_continuation","correct_square","correct_selector","correct_oracle","gain_over_calibrated_pp","gain_over_stronger_pp","oracle_fraction_calibrated_pct","oracle_fraction_stronger_pct")

def make_features(z):
    result=[]
    for i in range(0,len(z),256):
        zz=z[i:i+256].astype(np.float64)
        logp=zz-logsumexp(zz,axis=1)[:,None]
        p=np.exp(logp)
        best=np.partition(p,-2,axis=1)[:,-2:]
        result.append(np.stack([best[:,1],-(p*logp).sum(1),best[:,1]-best[:,0]],axis=1))
    return np.vstack(result)

def prepare(model,split):
    from fit_rules import block
    data=np.load(PROJECT/"extensions/calibrated_reference/inputs"/f"{split}_sources.npz",allow_pickle=False)
    ids,y=data["source_id"],data["label"]
    m,valid,first,msp=block(model,split,"first",ids,y)
    assert valid.all()
    probs=make_features(m)
    np.testing.assert_allclose(probs[:,0],msp,rtol=2e-7,atol=1e-10)
    out={"ids":ids,"labels":y,"features":probs,"msp":msp,"first":first}
    for action in ("continue","square"):
        a,complete,_,_=block(model,split,action,ids,y)
        pred=first.copy()
        for i in range(0,len(m),256):
            ix=np.flatnonzero(complete[i:i+256])+i
            p,q=(arr[ix].astype(np.float64) for arr in (m,a))
            pp=np.exp(p-logsumexp(p,axis=1)[:,None]);pq=np.exp(q-logsumexp(q,axis=1)[:,None])
            pred[ix]=(pp+pq).argmax(1)
        out[action]=pred
        if split=="test":
            rows=read_rows(PROJECT/"extensions/calibrated_reference/results"/model/f"{action}_decisions.csv.gz")
            np.testing.assert_array_equal(ids,[r["source_id"] for r in rows])
            np.testing.assert_array_equal(pred,[int(r["average"]) for r in rows])
    np.savez_compressed(OUT/f"selector_inputs_{model}_{split}.npz",**out)

def rank(order,multiplicity,cap):
    weights=multiplicity[order]
    eligible=np.searchsorted(np.cumsum(weights),cap,side="left")
    i=order[:eligible+1];w=weights[:eligible+1].copy()
    w[-1]-=int(w.sum())-cap
    ok=w>0
    return i[ok],w[ok]

def load_data(model,split,metadata):
    inputs=np.load(OUT/f"selector_inputs_{model}_{split}.npz",allow_pickle=False)
    ids,y=inputs["ids"],inputs["labels"]
    n_per=5 if split=="policy" else 40
    np.testing.assert_array_equal(y,np.repeat(np.arange(100,1000),n_per))
    msp=inputs["msp"]
    # Match the original deterministic order of this task's calibration/test requests.
    order=np.lexsort((ids,msp)) if model=="EventCLIP" and split=="test" else np.argsort(msp,kind="stable")
    vals=[]
    for key in ids:
        row=metadata[(split,key)]
        n, span, oi=int(row["n"]),int(row["span_us"]),float(row["oi"])
        assert n>0 and span>0 and np.isfinite(oi)
        vals.append([span/1000,n/(span/1000),oi])
    x=np.column_stack([inputs["features"],vals])
    if split=="test":
        frozen=read_rows(PROJECT/"extensions/calibrated_reference/results"/model/"square_decisions.csv.gz")
        flags=np.zeros(len(ids),bool);flags[order[:10800]]=True
        np.testing.assert_array_equal(flags,[int(row["requested"]) for row in frozen])
    return ids,x,order,inputs["continue"]==y,inputs["square"]==y

def fit(x,y,w):
    """Solve summed binary log loss + ||slope||²/2 with unpenalized intercept."""
    if not len(x) or np.all(y==y[0]):
        return np.array([0 if not len(y) or not y[0] else 1],dtype=float),None,None
    mean=np.average(x,axis=0,weights=w)
    sd=np.sqrt(np.average((x-mean)**2,axis=0,weights=w));sd[sd==0]=1
    z=np.column_stack([np.ones(len(x)),(x-mean)/sd])
    reg=np.eye(z.shape[1]);reg[0,0]=0
    beta=np.zeros(z.shape[1])
    for j in range(100):
        prob=expit(z@beta)
        grad=z.T@(w*(prob-y))+reg@beta
        if np.max(np.abs(grad))<1e-8:break
        hess=z.T@((w*prob*(1-prob))[:,None]*z)+reg
        step=np.linalg.solve(hess,grad)
        # Bound excessively large steps without affecting the optimum.
        beta-=step/max(1.,np.max(np.abs(step))/2)
    else:raise ArithmeticError("logistic refit did not converge")
    return beta,mean,sd

def run(model,metadata):
    p=load_data(model,"policy",metadata);t=load_data(model,"test",metadata)
    assert not set(p[0])&set(t[0])
    rng=np.random.default_rng(2026113002)
    draws=np.empty((2001,len(M_NAMES))); point={}
    for j in range(2001):
        weights=np.ones(900,dtype=np.int32) if j==0 else np.bincount(rng.integers(900,size=900),minlength=900)
        pi,pw=rank(p[2],np.repeat(weights,5),1350)
        ti,tw=rank(t[2],np.repeat(weights,40),10800)
        assert pw.sum()==1350 and tw.sum()==10800
        c0,s0=p[3][pi],p[4][pi]
        use=c0!=s0
        choose_s=bool(np.dot(pw,s0.astype(int))>np.dot(pw,c0.astype(int)))
        beta,mean,sd=fit(p[1][pi[use]],s0[use],pw[use])
        if mean is None:
            pred=np.full(len(ti),bool(beta[0])); prob=np.full(len(ti),beta[0])
        else:
            logits=(t[1][ti]-mean)@(beta[1:]/sd)+beta[0]
            prob=expit(logits);pred=logits>0
        correct_c,correct_s=t[3][ti],t[4][ti]
        counts=[int(tw@a.astype(int)) for a in (correct_c,correct_s,np.where(pred,correct_s,correct_c),correct_c|correct_s)]
        c,s,sel,oracle=counts; base=(s if choose_s else c);strong=max(c,s)
        draws[j]=[tw.sum(),pw[use].sum(),pw[use]@s0[use].astype(int),choose_s,tw@pred.astype(int),*counts,
                  100*(sel-base)/36000,100*(sel-strong)/36000,
                  100*(sel-base)/(oracle-base) if oracle>base else np.nan,
                  100*(sel-strong)/(oracle-strong) if oracle>strong else np.nan]
        if j==0:
            point={"model":model,"features":F_NAMES,"center":mean.tolist(),"scale":sd.tolist(),"intercept_slopes":beta.tolist(),"point":dict(zip(M_NAMES,draws[0]))}
            with gzip.open(OUT/f"selector_test_{model}.csv.gz","wt",newline="") as f:
                wr=csv.writer(f);wr.writerow(["source_id","square_probability","chose_square","continue_correct","square_correct"])
                wr.writerows(zip(t[0][ti],prob,pred.astype(int),correct_c.astype(int),correct_s.astype(int)))
    assert np.isfinite(draws).all()
    point["bootstrap"]={"seed":2026113002,"draws":2000,"method":"percentile 95%, paired whole-class rerank and refit",
                        "intervals":{key:np.quantile(draws[1:,i],[.025,.975]).tolist() for i,key in enumerate(M_NAMES)}}
    np.savez_compressed(OUT/f"selector_draws_{model}.npz",names=M_NAMES,point=draws[0],draws=draws[1:])
    (OUT/f"selector_{model}.json").write_text(json.dumps(point,indent=2)+"\n")
    print(model,[(key,point["point"][key],point["bootstrap"]["intervals"][key]) for key in M_NAMES[-4:]],flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=("prepare","run"));p.add_argument("--models",nargs="+",choices=MODELS,default=MODELS)
    a=p.parse_args()
    with threadpool_limits(1):
        if a.step=="prepare":
            for model in a.models:
                for split in ("policy","test"): prepare(model,split)
        else:
            with gzip.open(HERE.parent/"blocks/results/orientation_vertical.csv.gz","rt") as f:
                metadata={(r["split"],r["source_id"]):r for r in csv.DictReader(f) if r["action"]=="vertical" and int(r["budget"])==30000}
            for model in a.models:run(model,metadata)

if __name__=="__main__":main()