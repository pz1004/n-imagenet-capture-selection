"""Joint errors, allocation contrasts, class heterogeneity and recorded time in the 30% replay."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
STARTS = ("vertical","horizontal","square")
MODELS = {"R34-Hist":"histogram","CNX-DiST":"convnext","EventCLIP":"eventclip"}
START = PROJECT/"extensions/budget_starts"
BUDGET = PROJECT/"extensions/budget_inference/results"
FUSION = PROJECT/"extensions/reference_fusion/results"
OUT = HERE/"results"
OUT.mkdir(exist_ok=True)
N = 36_000
RULES = ("replacement","averaging")
ref = pd.read_csv(START/"results/estimates.csv").query("population == 'all'").set_index(["model","start","follow","rule","metric"])
def estimate(model,start,action,rule,metric):
    return ref.loc[(model,start,action,rule,metric)]

def metadata(ids):
    paths = PROJECT/"extensions/strong_reference/outputs"
    first, follow = {}, {}
    for start in STARTS:
        first[start] = pd.read_csv(paths/("first" if start=="vertical" else start)/"predictions.csv").set_index("source_id").loc[ids]
        follow[start] = pd.read_csv((paths/"continue" if start=="vertical" else START/"outputs"/start/"continue/eventclip")/"predictions.csv").set_index("source_id").loc[ids]
        assert (first[start].index==ids).all() and (follow[start].index==ids).all()
    return first,follow

def counts(row, first, second, averaged, selected):
    base, rep, avg = first[selected], second[selected], averaged[selected]
    a,b,c,d = [int(v.sum()) for v in (base & rep,base & ~rep,~base & rep,~base & ~rep)]
    assert a+b+c+d==len(base)
    return dict(row, n=len(base),both_correct=a,first_only=b,follow_only=c,both_wrong=d,
                yule_q=(a*d-b*c)/(a*d+b*c) if a*d+b*c else np.nan,
                double_fault_pct=100*d/len(base), average_minus_replace_on_scored_pp=100*(avg.mean()-rep.mean()))

def measure():
    diversity, sensitivity, summary, classes, tests, raw_synth = [], [], [], [], [], []
    rng = np.random.default_rng(20261202)
    for model,state in MODELS.items():
        df = pd.read_csv(START/f"results/decisions_{state}.csv.gz")
        y,ids = df.label.to_numpy(), df.source_id.to_numpy()
        assert len(ids)==len(set(ids))==N
        np.testing.assert_array_equal(y,np.repeat(np.arange(100,1000),40))
        firstmeta, contmeta = metadata(ids)
        effects, comparisons = [], []
        for start in STARTS:
            g = df[start+"_requested"].to_numpy(bool)
            assert g.sum()==10800
            base = df[start+"_first_class"].to_numpy()==y
            fc = ((firstmeta[start].stop-firstmeta[start].start)==30_000).to_numpy()
            first_ms = ((firstmeta[start].last_us-firstmeta[start].first_us)/1000).to_numpy()
            cont_ms = np.where(contmeta[start].last_us>=0,contmeta[start].last_us-firstmeta[start].last_us,0)/1000
            assert np.min(cont_ms)>=0 and np.min(first_ms)>=0
            for action in (*("continue",),*(s for s in STARTS if s!=start)):
                physical = start if action=="continue" else action
                pref = start+"_"+physical
                rep = df[pref+"_replacement"].to_numpy()==y
                avg = df[pref+"_averaging"].to_numpy()==y
                valid = df[pref+"_complete"].to_numpy(bool)
                common = valid & fc
                paired = common & df[f"{start}_{start}_complete"].to_numpy(bool)
                if action=="continue" and start!="square":
                    paired &= df[f"{start}_square_complete"].to_numpy(bool)
                if action!="continue":
                    added_ms = ((firstmeta[physical].last_us-firstmeta[physical].first_us)/1000).to_numpy()
                else:
                    added_ms = cont_ms
                assert np.min(added_ms)>=0
                for key,mask in (("directed",g),("all",np.ones(N,bool))):
                    cell = dict(model=model,start=start,action=action,population=key)
                    div = counts(cell,base,rep,avg,mask & common)
                    div["average_minus_replace_cohort_pp"] = 100*(np.count_nonzero(avg & mask)-np.count_nonzero(rep & mask))/N
                    div["complete_pair_fraction"] = div["n"]/mask.sum()
                    diversity.append(div)
                    if start!="square" and action in ("continue","square"):
                        sensitivity.append(counts(cell,base,rep,avg,mask & paired))
                for rule,end in (("replacement",rep),("averaging",avg)):
                    other = df[f"{start}_{start}_{rule}"].to_numpy()==y
                    d = end.astype(int)-other.astype(int)
                    directed = 100*np.mean(g*d)
                    random = 30*np.mean(d)
                    for measure,computed in (("minus_continuation",directed),("expected_random_minus_continuation",random)):
                        np.testing.assert_allclose(estimate(model,start,action,rule,measure).point,computed,atol=2e-12)
                    e=estimate(model,start,action,rule,"minus_continuation")
                    summary.append(dict(model=model,start=start,follow=action,rule=rule,first_pct=100*base.mean(),changed_minus_stop_pp=100*np.mean(g*(end.astype(int)-base.astype(int))),
                                    delta_pp=directed,whole_lo=e.whole_lo,whole_hi=e.whole_hi,per_100_requests=directed/0.3,
                                    first_span_ms=first_ms.mean(),follow_policy_ms=first_ms.mean()+added_ms[g].sum()/N,
                                    continue_policy_ms=first_ms.mean()+cont_ms[g].sum()/N,
                                    plus_10ms_per_switched_request_ms=first_ms.mean()+added_ms[g].sum()/N+(3 if action!="continue" else 0)))
                    if action=="continue":
                        continue
                    raw_synth.append(dict(model=model,start=start,action=action,rule=rule,first_pct=100*base.mean(),random=random,directed=directed))
                    if (start,action) not in (("vertical","square"),("horizontal","vertical")):
                        continue
                    observed=100*(g*d).reshape(900,40).sum(axis=1)/40
                    effects.append(np.asarray(g*d,dtype=np.int8));comparisons.append((start,action,rule))
                    for cl,v in enumerate(observed,start=100):
                        classes.append(dict(model=model,start=start,action=action,rule=rule,target_class=cl,cohort_pp=v))
        # Shuffle class membership of the observed photo contributions together across the four comparisons.
        effect=np.stack(effects,axis=1)
        stat=lambda h: (100*h.reshape(900,40,-1).mean(axis=1)).var(axis=0,ddof=1)
        obs=stat(effect)
        null=np.empty((2000,4))
        for z in range(len(null)):
            null[z]=stat(effect[rng.permutation(N)])
        for j,(a,b,rule) in enumerate(comparisons):
            tests.append(dict(model=model,start=a,action=b,rule=rule,variance_pp2=obs[j],null_mean_variance_pp2=null[:,j].mean(),p_unadjusted=(1+(null[:,j]>=obs[j]).sum())/(1+len(null))))
    # Add the five-fit paired mean for the adapted vertical start.
    adapted=pd.read_csv(FUSION/"estimates.csv").query("state=='adapted_mean' and comparison=='absolute'").set_index(["allocation","rule","metric"])
    seed_first=[json.loads((FUSION/f"counts_seed{k}.json").read_text())["first_accuracy"] for k in range(1,6)]
    for a in ("horizontal","square"):
        for rule in RULES:
            rr="average" if rule=="averaging" else rule
            get=lambda al:adapted.loc[(al,rr,a+"_minus_continue"),"estimate"]
            raw_synth.append(dict(model="Adapted R34-Hist",start="vertical",action=a,rule=rule,first_pct=np.mean(seed_first),random=get("uniform"),directed=get("directed")))
    per=pd.DataFrame(tests)
    order=np.argsort(per.p_unadjusted)
    per["p_holm"]=np.nan
    per.loc[order,"p_holm"]=np.minimum(1,np.maximum.accumulate(np.arange(len(per),0,-1)*per.p_unadjusted.iloc[order].to_numpy()))
    per.to_csv(OUT/"class_permutation.csv",index=False)
    for name,rows in (("joint_correctness",diversity),("joint_matched",sensitivity),("cost",summary),("class_distribution",classes),("synthesis",raw_synth)):
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)
    cost=pd.DataFrame(summary)
    old=pd.read_csv(BUDGET/"timing.csv").query("allocation=='directed' and budget==30 and extra_delay_ms==0").set_index(["model","path"])
    for r in cost.query("start=='vertical'").itertuples():
        np.testing.assert_allclose(r.follow_policy_ms,old.loc[(r.model,r.follow),"total_ms"],atol=2e-13)
    for name,table in (("path_complete",diversity),("matched_complete",sensitivity)):
        pairs=pd.DataFrame(table).query("start!='square' and action in ['continue','square']").pivot(index=["model","start","population"],columns="action",values="yule_q")
        diff=pairs["square"]-pairs["continue"]
        df=pairs.assign(square_minus_continue=diff)
        df.to_csv(OUT/(name+"_q.csv"))
    rho=pd.DataFrame(diversity).groupby(["model","population"]).apply(lambda x:spearmanr(x.yule_q,x.average_minus_replace_on_scored_pp).statistic,include_groups=False)
    rho.to_csv(OUT/"diversity_spearman.csv")
    print("Tabulated",len(diversity),"joint tables,",len(raw_synth),"allocation contrasts and",len(summary),"costs.",flush=True)

if __name__=="__main__":
    measure()
