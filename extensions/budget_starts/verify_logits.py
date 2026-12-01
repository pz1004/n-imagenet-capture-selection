"""Reconstruct all published rotating-start decisions from aligned 1,000-class logits."""
import argparse
import csv
import gzip
from pathlib import Path
import numpy as np
from replay import HERE, STATES, STARTS, RULES, read

def read_block(folder,ids,y,short=None,prefix=''):
    csv_path=folder/'predictions.csv'
    pred_rows=read(csv_path if csv_path.exists() else csv_path.with_suffix('.csv.gz'))
    trained='s0_class' in pred_rows[0]
    ck,mk=('s0_class','s0_msp') if trained else ('prediction','msp')
    order={r['source_id']:j for j,r in enumerate(pred_rows)}
    ix=np.array([order[k] for k in ids]);rows=[pred_rows[i] for i in ix]
    assert len(set(order))==len(ids)
    np.testing.assert_array_equal(y,[int(r['label']) for r in rows])
    valid=np.array([r['evaluated'].lower() in ('1','true') for r in rows])
    complete=np.array([int(r['stop'])-int(r['start'])==30000 for r in rows])
    zv=np.load(folder/('logits_s0.npy' if trained else 'logits.npy'),mmap_mode='r')
    alt=read(short/'predictions.csv') if short else []
    si={r['source_id']:j for j,r in enumerate(alt)}
    if short:
        assert set(si)=={k for k,v in zip(ids,valid) if not v}
        zs=np.load(short/'logits.npy',mmap_mode='r')
    pred=np.array([int(r[ck]) for r in rows],dtype=np.int16)
    score=np.array([float(r[mk]) if v else np.nan for r,v in zip(rows,valid)])
    probs=np.empty((len(ids),1000),np.float64)
    for i in range(0,len(ids),256):
        sl=slice(i,i+256); zz=zv[ix[sl]].astype(np.float64)
        assert np.isnan(zz[~valid[sl]]).all() and np.isfinite(zz[valid[sl]]).all()
        vv=valid[sl].copy()
        if short:
            for j in np.flatnonzero(~vv):
                jj=si[ids[i+j]];r=alt[jj]
                assert int(r['label'])==y[i+j] and int(r['stop'])==int(rows[i+j]['stop']) and int(r['start'])==0
                zz[j]=zs[jj];pred[i+j]=int(r['prediction']);score[i+j]=float(r['msp'])
            vv[:]=True
        zz[~vv]=0.0;zz-=zz.max(1,keepdims=True);np.exp(zz,out=zz);zz/=zz.sum(1,keepdims=True)
        np.testing.assert_array_equal(zz[vv].argmax(1),pred[sl][vv])
        np.testing.assert_allclose(zz[vv].max(1),score[sl][vv],atol=3e-6,rtol=2e-6)
        probs[sl]=zz
    return pred,score,probs,complete


def verify(args,state):
    ext=args.repo_root/'extensions'
    old=ext/'strong_reference/outputs' if state=='eventclip' else ext/'reference_adaptation/predictions'/state/'test'
    new=args.inputs; rows=read(args.results/f'decisions_{state}.csv.gz')
    ids=np.array([r['source_id'] for r in rows]); y=np.array([int(r['label']) for r in rows])
    assert len(set(ids))==36000
    blocks=[]
    for j,s in enumerate(STARTS):
        first=read_block(old/('first' if j==0 else s),ids,y,new/s/'short_prefix'/state if j else None)
        cont=read_block((old/'continue' if j==0 else new/s/'continue'/state),ids,y)
        blocks.append((first,cont))
    common=np.logical_and.reduce([b[k][3] for b in blocks for k in (0,1)])
    np.testing.assert_array_equal(common,[int(r['all_six_complete']) for r in rows])
    for s,start in enumerate(STARTS):
        first,msp,p,_=blocks[s][0]
        np.testing.assert_array_equal(first,[int(r[start+'_first_class']) for r in rows])
        np.testing.assert_allclose(msp,[float(r[start+'_msp']) for r in rows],atol=3e-6,rtol=2e-6)
        for a,follow in enumerate(STARTS):
            pred,_,other,ok=blocks[a][int(a==s)]
            np.testing.assert_array_equal(ok,[int(r[start+'_'+follow+'_complete']) for r in rows])
            avg=np.concatenate([(p[i:i+256]+other[i:i+256]).argmax(1) for i in range(0,len(y),256)])
            for rule,v in zip(RULES,(pred,avg)):
                np.testing.assert_array_equal(np.where(ok,v,first),
                    [int(r[start+'_'+follow+'_'+rule]) for r in rows])
    print(state, 'verified 648,000 conditional decisions')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',type=Path,default=HERE.parents[1])
    p.add_argument('--inputs',type=Path,default=HERE/'outputs')
    p.add_argument('--results',type=Path,default=HERE/'results')
    p.add_argument('--model',choices=STATES,action='append')
    args=p.parse_args()
    for state in args.model or STATES:verify(args,state)
