"""Cross request lists and replacement outcomes at hash/chronological windows."""
from summarize import *
import importlib.util
spec=importlib.util.spec_from_file_location('reference_crossing',ROOT/'extensions/window_placement/replay.py')
cross=importlib.util.module_from_spec(spec);spec.loader.exec_module(cross)

def prediction(path,model):
    rr,ii=ordered(csvrows(path/'sources.csv'))
    if model=='convnext' and path.name in ('first','square'):
        # Preserve existing released hash confidence and selected classes exactly.
        before,_=ordered(csvrows(ROOT/'extensions/convnext/results/decisions.csv.gz'))
        pred='vertical_prediction' if path.name=='first' else 'square_prediction'
        return (np.array([int(r[pred]) for r in before]),
                np.array([float(r['vertical_msp']) for r in before]) if path.name=='first' else None,
                np.array([int(r['complete']) for r in rr],bool))
    logits=np.load(path/f'{model}.npy',mmap_mode='r')
    cls=np.full(N,-1);score=np.full(N,np.nan);valid=np.array([int(r['evaluated']) for r in rr],bool)
    for j in range(0,N,512):
        sl=slice(j,j+512);ok=valid[sl];v=logits[ii[sl]][ok].astype(np.float64)
        if len(v): cls[sl][ok]=v.argmax(1);score[sl][ok]=1/np.exp(v-v.max(1,keepdims=True)).sum(1)
    return cls,score,np.array([int(r['complete']) for r in rr],bool)

def crossing(model):
    first,score,out,meta=anchor(model)
    prefix=(out['square'][0]==y).astype(int)-(out['continue'][0]==y)
    root=SCRATCH/'hash30000'
    h0,hscore,_=prediction(root/'vertical/first',model)
    c,_,c_ok=prediction(root/'vertical/continue',model);s,_,s_ok=prediction(root/'square/square',model)
    assert (c[~c_ok]==-1).all() and (s>=0).all()
    h=(s==y).astype(int)-(np.where(c_ok,c,h0)==y)
    # New ties use the frozen ID ordering. Published CNX hash and prefix request sets
    # are rechecked; the original R34 crossing is retained from released outputs.
    pos=[np.lexsort((ids,ss)) for ss in (score,hscore)];ranks=np.asarray([np.argsort(x) for x in pos])
    if model=='convnext':
        cc=csvrows(ROOT/'extensions/square_budgets/results/convnext_test.csv.gz')
        cscore=np.array([float(r['msp']) for r in cc])
        assert np.array_equal(np.array([r['source_id'] for r in cc]),ids)
        assert set(np.argsort(cscore,kind='stable')[:K])==set(pos[1][:K])
    common=c_ok&s_ok&meta['continue']['complete'].astype(bool)&meta['square']['complete'].astype(bool)
    effects=np.stack([prefix,h]);pt=cross.window_statistics(ranks,effects,common,np.arange(N))
    boot={}
    for design,seed in [('whole_class',2026113002),('within_class',2026113001)]:
        rng=np.random.default_rng(seed)
        samples=np.asarray([cross.window_statistics(ranks,effects,common,cross.indices(rng,design,False)) for _ in range(2000)])
        boot[design]=samples
    rr=[]
    for i,k in enumerate(cross.WINDOW_COLUMNS):
        p=dict(model=model,metric=k,point_pp=pt[i])
        for d,vals in boot.items():
            lo,hi=np.percentile(vals[:,i],[2.5,97.5]);p[d+'_lo']=lo;p[d+'_hi']=hi
        rr.append(p)
    overlap=len(set(pos[0][:K])&set(pos[1][:K]))
    counts={}
    for pop,subset in [('all',np.ones(N,bool)),('common_complete',common)]:
        for req,rank in zip(['prefix','hash'],ranks):
            for obs,ds in zip(['prefix','hash'],effects):
                chosen=(rank<K)&subset
                counts[f'{pop}.{req}_requests.{obs}_outcomes']=dict(n=int(subset.sum()),requested=int(chosen.sum()),square_only=int(np.sum(chosen&(ds==1))),continue_only=int(np.sum(chosen&(ds==-1))))
    baseline=np.load(RESULT/f'draws_events30000_{model}.npy')[:,0]
    np.testing.assert_allclose(boot['whole_class'][:,0],baseline,atol=1e-13,rtol=0)
    dump(RESULT/f'crossing_{model}.json',dict(n_common=int(common.sum()),request_overlap=overlap,counts=counts,prefix_anchor_draws_verified=2000,rows=rr))
    np.savez(RESULT/f'crossing_draws_{model}.npz',**boot)
    with gzip.open(RESULT/f'crossing_decisions_{model}.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow(['source_id','label','msp_prefix','msp_hash','common_complete','prefix_effect','hash_effect']);w.writerows(zip(ids,y,score,hscore,common.astype(int),prefix,h))

if __name__=='__main__':
    for model in ('convnext','eventclip'): crossing(model)
