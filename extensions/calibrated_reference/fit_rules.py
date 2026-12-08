"""Fit and compare the frozen calibration rules on a paired 30% request budget."""
import argparse
import csv
import ctypes
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = Path(os.environ.get('FUSION_OUTPUT', HERE / 'recomputed'))
REF = HERE
ACTIONS = ('continue','horizontal','square')
MODELS = ('R34-Hist','CNX-DiST','EventCLIP')
DESIGNS = ('within_class','whole_class')
RULES = ('average','stack','product')
KERNEL = ctypes.CDLL(str(HERE / 'likelihood.so')).row_derivatives
DOUBLE = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
INT = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
KERNEL.argtypes = [DOUBLE,ctypes.c_int,ctypes.c_int,INT,INT,DOUBLE,DOUBLE,ctypes.c_bool,ctypes.c_bool]
KERNEL.restype = None
CAL = TRUE_CAL = FIT_WEIGHT = CENTER = DERIV = None

def source(model, split, action):
    return HERE / 'inputs' / model / split / action

def read_rows(file):
    with (gzip.open if file.suffix == '.gz' else open)(file,'rt',newline='') as stream:
        return list(csv.DictReader(stream))

def block(model,split,action,ids,labels):
    p = source(model,split,action)
    hashes = json.loads((p/'receipt.json').read_text())['files']
    rowpath = p / next(k for k in hashes if k.endswith(('.csv','.csv.gz')))
    zpath = p / ('logits.npy' if 'logits.npy' in hashes else 'logits_s0.npy')
    for file in (rowpath,zpath):
        with file.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest() == hashes[file.name]
    rows = read_rows(rowpath)
    ix = {r['source_id']:i for i,r in enumerate(rows)}
    assert len(rows) == len(ix) == len(ids) and set(ids) == ix.keys()
    o = np.array([ix[key] for key in ids])
    rows = [rows[i] for i in o]
    np.testing.assert_array_equal(labels,[int(r['label']) for r in rows])
    valid = np.array([r['evaluated'].lower() in ('true','1') for r in rows])
    n = np.array([int(r['stop']) - int(r['start']) for r in rows])
    if action == 'first':
        assert valid.all() and n.min() > 0 and n.max() <= 30000
    else:
        np.testing.assert_array_equal(valid,n == 30000)
    z = np.load(zpath,mmap_mode='r')[o]
    assert z.shape == (len(ids),1000) and np.isfinite(z[valid]).all() and np.isnan(z[~valid]).all()
    pk,sk = ('prediction','msp') if 'prediction' in rows[0] else ('s0_class','s0_msp')
    cls = np.array([int(r[pk]) if v else -1 for r,v in zip(rows,valid)],np.int16)
    msp = np.array([float(r[sk]) if v else 0. for r,v in zip(rows,valid)])
    for lo in range(0,len(rows),512):
        sl=slice(lo,lo+512)
        if valid[sl].any():
            zz=z[sl][valid[sl]].astype(float)
            np.testing.assert_array_equal(cls[sl][valid[sl]],zz.argmax(1))
            np.testing.assert_allclose(msp[sl][valid[sl]],np.exp(zz.max(1)-logsumexp(zz,axis=1)),rtol=2e-7,atol=1e-10)
    return z,valid,cls,msp

def prep_weights(model,cal,test,ids,ci):
    corder=np.argsort(cal,kind='stable')
    torder=np.lexsort((ids,test)) if model=='EventCLIP' else np.argsort(test,kind='stable')
    def rank(w,order,k):
        a=w[order]
        return np.minimum(a,np.maximum(k-np.cumsum(a,dtype=np.int32)+a,0))
    def fill(sample,wc,wt):
        c=rank(wc,corder,1350); t=rank(wt,torder,10800)
        assert c.sum()==1350 and t.sum()==10800
        calq[sample,corder]=c; testq[sample,torder]=t
        first_correct[sample]=wt @ ci
    calq = np.zeros((4001,4500),np.uint8)
    testq = np.zeros((4001,36000),np.uint8)
    first_correct=np.zeros(4001,np.int32)
    fill(0,np.ones(4500,np.int32),np.ones(36000,np.int32))
    for design in range(2):
        trng=np.random.default_rng(2026113001+design)
        crng=np.random.default_rng(2026120101)
        for j in range(2000):
            if design:
                w=np.bincount(trng.integers(900,size=900),minlength=900)
                wc,wt=np.repeat(w,5),np.repeat(w,40)
            else:
                ti=(40*np.arange(900)[:,None]+trng.integers(40,size=(900,40))).ravel()
                pi=(5*np.arange(900)[:,None]+crng.integers(5,size=(900,5))).ravel()
                wc,wt=np.bincount(pi,minlength=4500),np.bincount(ti,minlength=36000)
            assert wc.max()<256 and wt.max()<256
            fill(1+2000*design+j,wc,wt)
    return calq,testq,first_correct

def features(a,b):
    a=a.astype(np.float64);b=b.astype(np.float64)
    a-=logsumexp(a,axis=1)[:,None];b-=logsumexp(b,axis=1)[:,None]
    return np.stack((a,b,np.minimum(a,b)),axis=1)

def derivative(theta,counts,aggregate):
    out=np.zeros(13 if aggregate else (len(counts),13))
    KERNEL(CAL,len(counts),1000,TRUE_CAL,counts,theta,out,aggregate,True)
    assert np.isfinite(out).all()
    return out

def step(theta,sums):
    gradient=sums[:5].copy()
    gradient[:3]+=.01*theta[:3]
    h=sums[[5,6,7,6,8,9,7,9,10]].reshape(3,3)+.01*np.eye(3)
    return np.r_[np.linalg.solve(h,gradient[:3]),gradient[3:]/sums[11:]],np.max(np.abs(gradient))

def fit(i):
    w=np.ascontiguousarray(FIT_WEIGHT[i],np.int32)
    if i:
        theta=CENTER-step(CENTER,w @ DERIV/w.sum())[0]
    else:
        theta=np.array([.5,.5,0.,.7,.7])
    for it in range(25):
        d,res=step(theta,derivative(theta,w,True)/w.sum())
        if res<1e-8:
            assert np.all(theta[3:]>0)
            return np.r_[theta,res,it+1]
        # Dampen unusually large initialization steps, preserving the score-equation solution.
        theta -= d/max(1.,np.abs(d).max()/1.)
    raise ArithmeticError((i,theta,res))

def fitted(za,zb,y,valid,q,workers):
    global CAL,TRUE_CAL,FIT_WEIGHT,CENTER,DERIV
    use=valid & np.any(q,axis=0)
    CAL=features(za[use],zb[use]); TRUE_CAL=np.ascontiguousarray(y[use],np.int32)
    FIT_WEIGHT=np.ascontiguousarray(q[:,use])
    point=fit(0)
    CENTER=point[:5].copy()
    DERIV=derivative(CENTER,np.ones(len(CAL),np.int32),False)
    params=np.empty((4001,7))
    params[0]=point
    with mp.get_context('fork').Pool(workers) as pool:
        for j,theta in enumerate(pool.imap(fit,range(1,4001),chunksize=8)):
            params[j+1]=theta
    return params

def class_scores(x,t,rule):
    return np.einsum('rdc,d->rc',x[:,:len(t)],t) if rule!='average' else np.exp(x[:,0])+np.exp(x[:,1])

def predictions(za,zb,y,valid,params,q,base):
    """Screen by a box bounding ALL refits, then exactly compare every live rival."""
    ids=np.flatnonzero(valid)
    pred=np.tile(za.argmax(1),(3,1)).astype(np.int16)
    n=len(y)
    all_delta=np.empty((4001,3),np.int32)
    # Average is invariant to resampling. Fitted rules vary for each draw.
    for ri,rule in enumerate(RULES):
        theta=params[:,:3] if rule=='stack' else params[:,3:5]
        lo,hi=theta.min(axis=0),theta.max(axis=0)
        center=(hi+lo)*.5; span=(hi-lo)*.5
        parts=[]; exact_ids=[]; ties=[]; counts=[]
        uniform=np.zeros(n,bool)
        for start in range(0,len(ids),256):
            row=ids[start:start+256]
            x=features(za[row],zb[row])
            scores=class_scores(x,theta[0],rule)
            pred[ri,row]=scores.argmax(1)
            if rule=='average':
                continue
            eligible=np.any(q[:,row],axis=0)
            row=row[eligible]
            if not len(row):
                continue
            xs=x[eligible,:len(center)]
            dep=xs-xs[np.arange(len(row)),:,y[row]][:,:,None]
            mid=class_scores(dep,center,rule)
            rad=class_scores(np.abs(dep),span,rule)
            rivals=np.arange(1000)[None,:]!=y[row,None]
            possible=(mid+rad>=-1e-10)&rivals
            lost=((mid-rad>1e-10)&rivals).any(1)
            uniform[row]=~lost
            for j in np.flatnonzero(possible.any(1)&~lost):
                idx=np.flatnonzero(possible[j]); exact_ids.append(row[j]); counts.append(len(idx))
                parts.append(dep[j][:,idx].T)
                ties.extend(idx<y[row[j]])
        if rule=='average':
            all_delta[:,ri]=np.einsum('dr,r->d',q,(pred[ri]==y).astype(np.int32)-base,dtype=np.int32)
            continue
        uniform[~valid]=base[~valid]
        # Unrequested rows outside the union have no contribution.
        fixed=uniform.astype(np.int8)-base
        all_delta[:,ri]=np.einsum('dr,r->d',q,fixed,dtype=np.int32)
        if parts:
            dif=np.ascontiguousarray(np.vstack(parts)); ties=np.array(ties)
            ids_h=np.array(exact_ids); starts=np.r_[0,np.cumsum(counts)[:-1]]
            for begin in range(0,4001,32):
                end=min(4001,begin+32)
                results=dif @ theta[begin:end].T
                loses=np.logical_or.reduceat((results>0)|((results==0)&ties[:,None]),starts,axis=0).T
                known=q[begin:end,ids_h]
                all_delta[begin:end,ri]-=np.sum(known*loses,axis=1,dtype=np.int32)
        assert all_delta[0,ri]==q[0] @ ((pred[ri]==y).astype(np.int32)-base)
    return pred,all_delta

def run(model,workers):
    path=OUT/model;path.mkdir(parents=True,exist_ok=True)
    arrays=[np.load(REF/'inputs'/f'{split}_sources.npz') for split in ('policy','test')]
    ids,labels=zip(*[(s['source_id'],s['label']) for s in arrays])
    assert not set(ids[0]).intersection(ids[1])
    for y,k in zip(labels,(5,40)):
        np.testing.assert_array_equal(y,np.repeat(np.arange(100,1000),k))
    cp,_,ccls,cs=block(model,'policy','first',ids[0],labels[0])
    tp,_,tcls,ts=block(model,'test','first',ids[1],labels[1])
    first_ok=(tcls==labels[1]).astype(np.int32)
    cq,tq,first_count=prep_weights(model,cs,ts,ids[1],first_ok)
    for a in ACTIONS:
        if (path/f'{a}_summary.json').exists():continue
        cb,cv,_,_=block(model,'policy',a,ids[0],labels[0])
        tb,tv,_,_=block(model,'test',a,ids[1],labels[1])
        fit_path=path/f'{a}_parameters.npy'
        if fit_path.exists():
            params=np.load(fit_path)
        else:
            params=fitted(cp,cb,labels[0],cv,cq,workers)
            np.save(fit_path,params)
        pred,delta=predictions(tp,tb,labels[1],tv,params,tq,first_ok)
        np.save(path/f'{a}_correct.npy',delta+first_count[:,None])
        point={}
        for j,rule in enumerate(RULES):
            requested=tq[0].astype(bool)
            c=(np.where(requested,pred[j],tcls)==labels[1])
            rescue=int(((~first_ok.astype(bool))&c).sum());loss=int((first_ok.astype(bool)&~c).sum())
            assert c.sum()==delta[0,j]+first_count[0]==first_count[0]+rescue-loss
            point[rule]=dict(correct=int(c.sum()),rescues=rescue,losses=loss)
        with gzip.open(path/f'{a}_decisions.csv.gz','wt',newline='') as f:
            w=csv.writer(f);w.writerow(('source_id','label','requested','complete','first',*RULES));w.writerows(zip(ids[1],labels[1],tq[0],tv.astype(np.int8),tcls,*pred))
        info=dict(action=a,model=model,rules=point,complete_policy=int(cq[0]@cv.astype(np.int32)),complete_test=int(tq[0]@tv.astype(np.int32)),params=params[0].tolist(),max_gradient=params[:,5].max())
        (path/f'{a}_summary.json').write_text(json.dumps(info,indent=2)+'\n')
        print(a,info,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',choices=MODELS);p.add_argument('--workers',type=int,default=6)
    a=p.parse_args();run(a.model,a.workers)
