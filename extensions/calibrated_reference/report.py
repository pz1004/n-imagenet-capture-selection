"""Cross-check the earlier arithmetic-mean estimates and generate the tables."""
import csv
import json
import numpy as np
from fit_rules import OUT, ROOT, REF, ACTIONS, MODELS, RULES, DESIGNS

def main():
    values=[]
    joins=[]
    positive=[]
    for model in MODELS:
        scores=np.stack([np.load(OUT/model/f'{a}_correct.npy') for a in ACTIONS],axis=2)*(100/36000)
        point=[json.loads((OUT/model/f'{a}_summary.json').read_text()) for a in ACTIONS]
        # All archived averages and 4000 paired draws in each model must match.
        if model=='EventCLIP':
            p=ROOT/'strong_reference/results'
            ss=json.loads((p/'summary.json').read_text())
            for k,a in enumerate(ACTIONS):
                assert abs(scores[0,0,k]-ss['policies']['average.'+a]['accuracy_pct'])<1e-10
            old=np.load(p/'paired_draws.npz'); nc=old['columns'].tolist()
            for d,design in enumerate(DESIGNS):
                for j,a in enumerate(ACTIONS[1:],1):
                    v=old[design][:,nc.index('directed.average.'+a+'_minus_continue')]
                    np.testing.assert_allclose(scores[1+2000*d:2001+2000*d,0,j]-scores[1+2000*d:2001+2000*d,0,0],v,atol=2e-12)
        else:
            name='released' if model=='R34-Hist' else 'convnext'
            p=ROOT/'reference_fusion/results'
            idx=json.loads((p/'axes.json').read_text())['state'].index(name)
            orig=np.load(p/'point.npy')[idx,1,0,:3]
            np.testing.assert_allclose(scores[0,0,:],orig,atol=2e-12)
            for d,design in enumerate(DESIGNS):
                orig=np.load(p/f'{design}.npy')[:,idx,1,0,:3]
                np.testing.assert_allclose(scores[1+2000*d:2001+2000*d,0,:],orig,atol=2e-12)
        joins.append(model)
        diff=scores-scores[:,:,[0]]
        for j,rule in enumerate(RULES):
            for a,metric in enumerate(ACTIONS):
                report=[('cohort_accuracy',scores[:,j,a])]
                if a:report.extend([('minus_continuation',diff[:,j,a]),('change_in_contrast_from_average',diff[:,j,a]-diff[:,0,a])])
                for meas,x in report:
                    inter=[np.quantile(x[sl],[.025,.975]) for sl in (slice(1,2001),slice(2001,None))]
                    values.append([model,rule,metric,meas,x[0],*inter[0],*inter[1]])
        positive.append(float(np.quantile(diff[2001:,1,2],.025))>0)
    with (OUT/'estimates.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(('classifier','decision_rule','action','metric','estimate','within_low','within_high','whole_low','whole_high'));w.writerows(values)
    result={'passes':sum(positive)>=2,'positive_square_over_continuation':dict(zip(MODELS,positive)),'historical_average_checks':joins}
    (OUT/'gate.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':
    main()
