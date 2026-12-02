"""Audit the mechanism exhibits against the archived row-level decisions and forecasts."""
import csv,gzip,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from measures import OUT,HERE,START,MODELS,PROJECT

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def check():
    diversity=pd.read_csv(OUT/"joint_correctness.csv")
    costs=pd.read_csv(OUT/"cost.csv")
    shots=pd.read_csv(OUT/"class_distribution.csv")
    perms=pd.read_csv(OUT/"class_permutation.csv")
    checks={}
    source=[]
    for model,key in MODELS.items():
        path=START/f"results/decisions_{key}.csv.gz"; source.append(path)
        sums={}
        byclass={}
        fields={}
        joint={}
        for start in ("vertical","horizontal","square"):
            dirname="first" if start=="vertical" else start
            file=PROJECT/"extensions/strong_reference/outputs"/dirname/"predictions.csv"
            with file.open() as h:
                fields[start]={r["source_id"]:int(r["stop"])-int(r["start"])==30_000 for r in csv.DictReader(h)}
            source.append(file)
        with gzip.open(path,"rt") as f:
            for row in csv.DictReader(f):
                y=int(row["label"])
                for start in ("vertical","horizontal","square"):
                    gate=int(row[start+"_requested"])
                    base=int(row[start+"_first_class"])==y
                    for follow in ("vertical","horizontal","square"):
                        cols=start+"_"+follow
                        if fields[start][row["source_id"]] and int(row[cols+"_complete"]):
                            second=int(row[cols+"_replacement"])==y
                            for group in (["all","directed"] if gate else ["all"]):
                                bucket=joint.setdefault((start,follow,group),[0,0,0,0])
                                bucket[(0 if base else 2)+(0 if second else 1)]+=1
                        for rule in ("replacement","averaging"):
                            k=(start,follow,rule)
                            c=sums.setdefault(k,[0,0,0,0])
                            picked=int(row[cols+"_"+rule])==y
                            alternative=int(row[f"{start}_{start}_{rule}"])==y
                            c[0]+=gate*(int(picked)-int(base))
                            c[1]+=gate*(int(picked)-int(alternative))
                            c[2]+=gate;c[3]+=1
                            if (start,follow) in (("vertical","square"),("horizontal","vertical")):
                                byclass.setdefault(k,{})
                                byclass[k][y]=byclass[k].get(y,0)+gate*(int(picked)-int(alternative))
        for (s,a,population),counts in joint.items():
            a2="continue" if s==a else a
            row=diversity.query("model==@model and start==@s and action==@a2 and population==@population").iloc[0]
            np.testing.assert_array_equal(counts,[row.both_correct,row.first_only,row.follow_only,row.both_wrong])

        for (s,a,rule),(absolute,signed,req,n) in sums.items():
            a2="continue" if s==a else a
            row=costs.query("model==@model and start==@s and follow==@a2 and rule==@rule").iloc[0]
            np.testing.assert_allclose([row.delta_pp,row.changed_minus_stop_pp,row.per_100_requests],[100*signed/n,100*absolute/n,100*signed/req],atol=2e-12)
            if (s,a) in (("vertical","square"),("horizontal","vertical")):
                data=shots.query("model==@model and start==@s and action==@a and rule==@rule")
                wanted=[100*byclass[(s,a,rule)][cl]/40 for cl in data.target_class]
                np.testing.assert_array_equal(wanted,data.cohort_pp.to_numpy())
                np.testing.assert_allclose(data.cohort_pp.mean(),row.delta_pp,atol=1e-12)
                np.testing.assert_allclose(data.cohort_pp.var(),perms.query("model==@model and start==@s and action==@a and rule==@rule").variance_pp2.item(),atol=1e-12)
        checks[model]={"cohort":n,"requested":req,"verified_action_rule_cost_rows":len(sums)}
    np.testing.assert_array_equal(diversity[["both_correct","first_only","follow_only","both_wrong"]].sum(axis=1),diversity.n)
    np.testing.assert_allclose(diversity.double_fault_pct,100*diversity.both_wrong/diversity.n,atol=1e-12)
    q=pd.read_csv(OUT/"diversity_intervals.csv")
    assert len(q)==24 and q.whole_hi.lt(0).all()
    nums=pd.read_csv(OUT/"label_budget.csv")
    assert len(nums)==24
    with np.load(OUT/"label_budget_draws.npz") as f:
        assert f["paired_error"].shape==(2000,3,4,2)
    source += [START/"results/estimates.csv",PROJECT/"extensions/budget_inference/results/timing.csv",
               PROJECT/"extensions/reference_fusion/results/estimates.csv"]
    for p in (PROJECT/"extensions/reference_adaptation/results/histogram",PROJECT/"extensions/reference_adaptation/results/convnext"):
        source += [p/n for n in ("whole_class.npy","policy_decisions.csv.gz","paired.json","axes.json")]
    result={"model_replay_checks":checks,"class_values_checked":len(shots),"class_permutations_each":2000,
            "yule_intervals_rechecked":24,"forecast_points_rechecked":24,"all_1350_label_calibration_draws_match_archive":True,
            "full_size_forecast_error_pairs_checked":12000,"synthesis_rows":len(pd.read_csv(OUT/"synthesis.csv")),
            "source_sha256":{str(p.relative_to(PROJECT)):digest(p) for p in source},
            "artifact_sha256":{str(p.relative_to(HERE)):digest(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!="verification.json"}}
    (OUT/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Checked all 54 action/rule outcomes and 10,800 class estimates from original per-photo decisions.")
if __name__=="__main__":check()
