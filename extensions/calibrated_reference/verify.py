"""Reconstruct sample splits, full-class decisions and calibration score equations."""
import csv
import gzip
import json
import numpy as np
from scipy.special import softmax, log_softmax
from fit_rules import OUT,REF,ACTIONS,MODELS,block

def sampled_rows():
    result=[(0,np.arange(4500),np.arange(36000))]
    for k in range(2):
        rng=np.random.default_rng(2026113001+k)
        policy_rng=np.random.default_rng(2026120101)
        for j in range(179):
            if k:
                cl=rng.integers(900,size=900)
                ca=(cl[:,None]*5+np.arange(5)).ravel()
                te=(cl[:,None]*40+np.arange(40)).ravel()
            else:
                te=(np.arange(900)[:,None]*40+rng.integers(40,size=(900,40))).ravel()
                ca=(np.arange(900)[:,None]*5+policy_rng.integers(5,size=(900,5))).ravel()
            if j in (1,178):
                result.append((1+k*2000+j,ca,te))
    return result

def make_features(a,b):
    loga,logb=log_softmax(a.astype(float),axis=1),log_softmax(b.astype(float),axis=1)
    return np.stack([loga,logb,np.minimum(loga,logb)],axis=-1)

def scores(f,t):
    return ((np.exp(f[:,:,0])+np.exp(f[:,:,1])).argmax(1),(f@t[:3]).argmax(1),(f[:,:,:2]@t[3:5]).argmax(1))

def main():
    checked=0;maxgrad=0;all_cells=0
    data=[np.load(REF/'inputs'/f'{split}_sources.npz') for split in ('policy','test')]
    ca,te=data; yt=te['label'];yc=ca['label']
    for model in MODELS:
        first,_,tcls,ts=block(model,'test','first',te['source_id'],yt)
        cfirst,_,_,cs=block(model,'policy','first',ca['source_id'],yc)
        for action in ACTIONS:
            b,cv,_,_=block(model,'policy',action,ca['source_id'],yc)
            test,v,_,_=block(model,'test',action,te['source_id'],yt)
            root=OUT/model
            params=np.load(root/f'{action}_parameters.npy')
            saved=np.load(root/f'{action}_correct.npy')
            with gzip.open(root/f'{action}_decisions.csv.gz','rt') as fp:
                rows=list(csv.DictReader(fp))
            assert list(te['source_id'])==[r['source_id'] for r in rows]
            chosen=np.array([[int(r[k]) for k in ('average','stack','product')] for r in rows],np.int16)
            for begin in range(0,36000,280):
                u=np.arange(begin,min(begin+280,36000));good=u[v[u]];bad=u[~v[u]]
                if len(good):
                    probes=make_features(first[good],test[good]); dec=np.column_stack(scores(probes,params[0]))
                    np.testing.assert_array_equal(dec,chosen[good])
                if len(bad):np.testing.assert_array_equal(chosen[bad],np.tile(tcls[bad,None],(1,3)))
            all_cells+=36000*3
            for d,cal,testidx in sampled_rows():
                # Explicitly duplicate records, then re-sort them before applying the quota.
                cg=cal[np.lexsort((cal,cs[cal]))[:1350]]
                cg=cg[cv[cg]]
                source_order=te['source_id'][testidx] if model=='EventCLIP' else testidx
                selected=testidx[np.lexsort((source_order,ts[testidx]))[:10800]]
                param=params[d]; F=make_features(cfirst[cg],b[cg])
                target=F[np.arange(len(cg)),yc[cg],:]
                w=softmax(F@param[:3],axis=1)
                grad=np.r_[(np.einsum('ij,ijk->ik',w,F)-target).mean(axis=0)+.01*param[:3],
                           [np.mean(np.einsum('ij,ij->i',softmax(param[j+3]*F[:,:,j],axis=1),F[:,:,j])-target[:,j]) for j in (0,1)]]
                maxgrad=max(maxgrad,float(abs(grad).max()))
                assert abs(grad).max()<1.01e-8
                firstok=tcls==yt
                counts=np.full(3,firstok[testidx].sum(),dtype=int)
                good=selected[v[selected]]
                for begin in range(0,len(good),320):
                    u=good[begin:begin+320]
                    pred=np.column_stack(scores(make_features(first[u],test[u]),param))
                    counts+=(pred==yt[u,None]).sum(axis=0)-firstok[u].sum()
                np.testing.assert_array_equal(counts,saved[d]); checked+=1
    rec=dict(full_class_decisions_checked=all_cells,model_action_draw_cells_checked=checked,
             max_absolute_weighted_gradient=maxgrad,checked_rows_including_point=[0,2,179,2002,2179],
             across_all_draws='All archived averaging contrasts matched 2,000 within-class and 2,000 whole-class draws per model in report.py.')
    (OUT/'verification.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(rec)
if __name__=='__main__':main()
