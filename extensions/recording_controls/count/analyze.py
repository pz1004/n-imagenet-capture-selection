"""Combine paired sparse controlled inputs with archived predictions and rerank each whole-class draw."""
from pathlib import Path
import os,sys,csv,gzip,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('RECORDING_PUBLIC_ROOT',HERE.parents[2])).resolve()
sys.path.insert(0,str(ROOT/'extensions/block_study/blocks'))
import summarize as prior
from config import sha,csvrows,dump,SCRATCH
SCORES=Path(os.environ.get('RECORDING_CONTROL_SCORES',str(ROOT/'runs/recording-controls/count')))
RESULT=Path(os.environ.get('COUNT_RESULTS',ROOT/'runs/recording-controls/count/results'))
RESULT.mkdir(exist_ok=True,parents=True)
MODELS=prior.MODELS
ACTIONS=('first','continue','square')
MODELNAME={'histogram':'R34-Hist','timestamp':'R34-TS','r34dist':'R34-DiST','convnext':'CNX-DiST','eventclip':'EventCLIP'}
RULES=('replacement','averaging')
N=len(prior.ids); K=10800
id_index={k:i for i,k in enumerate(prior.ids)}
def selections(score):
    rank=np.lexsort((prior.ids,score))
    mask=np.zeros(N,bool);mask[rank[:K]]=True
    return rank,mask

def load_raw(budget,arm,model):
    folder=SCRATCH/f'time{budget}'/('square' if arm=='square' else 'vertical')/arm
    receipt=json.loads((folder.parent/'receipt.json').read_text())['sha256']
    for p in ('sources.csv',f'{model}.npy')+(('native_multiview.npz',) if model=='eventclip' else ()):
        assert sha(folder/p)==receipt[f'{arm}/{p}']
    return prior.probs(folder,model)

def sparse_updates(control,budget,arm,model,p):
    if control=='raw' or (control=='match' and arm=='first'): return
    folder=SCORES/f'{control}_{budget}_{arm}'
    rec=json.loads((folder/'receipt.json').read_text())['sha256']
    table=folder/'sources.csv'; scores=folder/f'{model}.npy'
    assert sha(table)==rec[table.name] and sha(scores)==rec[scores.name]
    rr=csvrows(table);ix=np.array([id_index[r['source_id']] for r in rr])
    assert len(set(ix))==len(rr) and np.array_equal(prior.y[ix],[int(r['label']) for r in rr])
    p[ix]=np.load(scores,mmap_mode='r')

def load_bn(arm,model,state):
    cond='square' if arm=='square' else 'vertical';base=SCORES/'bn'/cond
    folder=base/arm
    rec=json.loads((base/'test.json').read_text())['sha256']
    for fn in ('sources.csv',f'{state}_{model}.npy'):
        assert sha(folder/fn)==rec[arm+'/'+fn]
    rr,ix=prior.ordered(csvrows(folder/'sources.csv'))
    valid=np.array([int(r['valid']) for r in rr],bool)
    n=np.array([int(r['events']) for r in rr])
    original_rows,_=prior.ordered(csvrows(SCRATCH/'time20000'/cond/arm/'sources.csv'))
    assert np.array_equal(valid,[bool(int(r['evaluated'])) for r in original_rows])
    assert np.array_equal(n,[int(r['stop'])-int(r['start']) for r in original_rows])
    z=np.load(folder/f'{state}_{model}.npy',mmap_mode='r')
    out=np.zeros((N,1000),float)
    for lo in range(0,N,256):
        sl=slice(lo,lo+256);mask=valid[sl];v=z[ix[sl]].astype(float)
        assert np.isfinite(v[mask]).all() and np.isnan(v[~mask]).all()
        u=v[mask];u-=u.max(1,keepdims=True);np.exp(u,out=u);out[sl][mask]=u/u.sum(1,keepdims=True)
    return out,{'evaluated':valid.astype(int),'complete':valid.astype(int),'start':np.zeros(N,int),'stop':n}

def one(budget,control,model):
    key=f'{budget}_{control}_{model}'
    dest=RESULT/f'summary_{key}.json'
    if dest.exists():return
    def get(arm):
        if control=='bn' or model not in MODELS:return load_bn(arm,model,'bn' if control=='bn' else 'released')
        p,m=load_raw(budget,arm,model)
        sparse_updates(control,budget,arm,model,p)
        return p,m
    first,fm=get('first');y=prior.y
    assert fm['evaluated'].all()
    base=first.argmax(1);score=first.max(1);rank,mask=selections(score)
    d={};counts={}
    for arm,m in [('first',fm)]+[(arm,None) for arm in ACTIONS[1:]]:
        if m is None:
            p,m=get(arm)
            ok=m['evaluated'].astype(bool)
            assert np.all(p[~ok]==0)
            d[arm]=np.stack([np.where(ok,p.argmax(1),base),(p+first).argmax(1)],axis=1)
            assert np.array_equal(d[arm][~ok],np.tile(base[~ok,None],(1,2)))
            del p
        n=m['stop']-m['start'];valid=m['evaluated'].astype(bool)
        counts[arm]={k:{'valid':int((m0&valid).sum()),'strict_below_30000':int((m0&valid&(n<30000)).sum()),'exact_30000':int((m0&valid&(n==30000)).sum())} for k,m0 in [('all',np.ones(N,bool)),('directed',mask)]}
    diff=(d['square']==y[:,None]).astype(int)-(d['continue']==y[:,None])
    pt=np.r_[100*diff[mask].sum(0)/N,30*diff.sum(0)/N]
    boot=prior.resample(rank,diff)
    ci=np.percentile(boot,[2.5,97.5],axis=0)
    baseline=RESULT/f'summary_{budget}_raw_{model}.json'
    if control=='raw':
        if model in MODELS:
            old=np.load(prior.RESULT/f'draws_time{budget}_{model}.npy');np.testing.assert_allclose(boot,old,atol=1e-10)
        delta_pt=np.zeros(4);delta_ci=np.zeros((2,4))
    else:
        pts=[r['gain'] for r in json.loads(baseline.read_text())['contrasts']]
        delta_pt=pt-pts
        raw_boot=np.load(RESULT/f'draws_{budget}_raw_{model}.npy')
        delta_ci=np.percentile(boot-raw_boot,[2.5,97.5],axis=0)
    np.save(RESULT/f'draws_{key}.npy',boot)
    cols=['source_id','label','first','msp','requested']+[a+'_'+r for a in ACTIONS[1:] for r in RULES]
    with gzip.open(RESULT/f'decisions_{key}.csv.gz','wt',newline='') as h:
        w=csv.writer(h);w.writerow(cols);w.writerows(zip(prior.ids,y,base,score,mask.astype(int),*d['continue'].T,*d['square'].T))
    results=[]
    for i in range(4):
        rule=i%2
        frac=mask.astype(float) if i<2 else .30*np.ones(N)
        acc={arm:100.*np.mean((1-frac)*(base==y)+frac*(d[arm][:,rule]==y)) for arm in ACTIONS[1:]}
        assert abs(acc['square']-acc['continue']-pt[i])<1e-10
        results.append(dict(budget=budget,control=control,model=model,allocation='directed' if i<2 else 'random',rule=RULES[rule],first=100*np.mean(base==y),**acc,gain=pt[i],lo=ci[0,i],hi=ci[1,i],change=delta_pt[i],change_lo=delta_ci[0,i],change_hi=delta_ci[1,i]))
    dump(dest,dict(contrasts=results,counts=counts,n=N,quota=K,bootstrap_draws=2000,bootstrap_seed=prior.SEED))
    print(key,pt,flush=True)

def prerequisites(b,kind):
    if kind=='bn':return all((SCORES/'bn'/cond/'test.json').exists() for cond in ('vertical','square'))
    if kind=='raw':return True
    arms=ACTIONS[1:] if kind=='match' else ACTIONS
    return all((SCORES/f'{kind}_{b}_{a}'/'receipt.json').exists() for a in arms)

def main():
    required=[(20000,'bn'),(20000,'cap'),(20000,'match'),(11442,'match')]
    missing=[pair for pair in required if not prerequisites(*pair)]
    if missing:
        raise FileNotFoundError(f'Extract all recording-controls count score archives into RECORDING_CONTROL_SCORES. Missing stages: {missing}')
    for b in (20000,11442):
        for kind in (('raw','match','cap','bn') if b==20000 else ('raw','match')):
            if not prerequisites(b,kind):continue
            models=('histogram','timestamp','r34dist') if kind=='bn' else MODELS
            if b==20000 and kind=='raw' and prerequisites(b,'bn'):models=(*models,'timestamp','r34dist')
            for model in models:one(b,kind,model)
    rr=[row for p in sorted(RESULT.glob('summary_*.json')) for row in json.loads(p.read_text())['contrasts']]
    if rr:
        with (RESULT/'all_contrasts.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
if __name__=='__main__':main()
