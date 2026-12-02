"""Reconstruct source decisions and rerank the 30% quota in paired class draws."""
from config import *
from datetime import datetime,timezone
RULES=('replacement','averaging'); ACTIONS=('continue','square')
DISPLAY=('R34-Hist','CNX-DiST','EventCLIP')
N=36000; K=10800; SEED=2026113002
g=json.loads((RESULT/'gate.json').read_text())
opts=[('events',30000),('events',60000)]+([('events',g['bmax'])] if g['bmax'] not in (None,30000,60000) else [])+[('time',g['time30_us']),('time',20000)]
man=sorted((r for r in csvrows(SPLIT) if r['split']=='test'),key=lambda r:(int(r['label']),hashlib.sha256(('split/'+r['source_id']).encode()).digest()[:8],r['source_id']))
ids=np.asarray([r['source_id'] for r in man]); y=np.array([int(r['label']) for r in man]); np.testing.assert_array_equal(y,np.repeat(np.arange(100,1000),40))

def ordered(rows):
    m={r['source_id']:i for i,r in enumerate(rows)}
    assert len(m)==len(rows)==len(ids) and set(ids)==m.keys()
    ii=np.array([m[k] for k in ids])
    np.testing.assert_array_equal(y,[int(rows[i]['label']) for i in ii])
    return [rows[i] for i in ii],ii

def probs(path,model):
    rows,ii=ordered(csvrows(path/'sources.csv'))
    meta={k:np.array([int(r[k]) for r in rows]) for k in ('start','stop','first_us','last_us','complete','evaluated','views')}
    valid=meta['evaluated'].astype(bool);multi=meta['views']>1
    z=np.load(path/f'{model}.npy',mmap_mode='r')
    out=np.zeros(z.shape,np.float64)
    for lo in range(0,len(z),256):
        sl=slice(lo,lo+256); mask=valid[sl]
        v=z[ii[sl]].astype(np.float64)
        assert np.isfinite(v[mask]).all() and np.isnan(v[~mask]).all()
        if mask.any():
            v=v[mask];v-=v.max(1,keepdims=True);np.exp(v,out=v);v/=v.sum(1,keepdims=True);out[sl][mask]=v
    if model=='eventclip' and np.any(multi):
        saved=np.load(path/'native_multiview.npz')
        subset,prob=saved['row'],saved['probs']
        idx=np.argsort(ii)[subset];np.testing.assert_array_equal(np.sort(idx),np.flatnonzero(multi))
        assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1,atol=2e-3)
        out[idx]=prob
    return out,meta

def staged(kind,b,model):
    src=SCRATCH/f'{kind}{b}'
    for c in ('vertical','square'):
        for fname,h in json.loads((src/c/'receipt.json').read_text())['sha256'].items():
            if fname.endswith(model+'.npy') or fname.endswith('sources.csv') or (model=='eventclip' and fname.endswith('multiview.npz')):
                assert sha(src/c/fname)==h
    f,fm=probs(src/'vertical'/'first',model)
    assert fm['evaluated'].all()
    first=f.argmax(1); score=f.max(1)
    decisions={}; meta={}
    for arm,c in zip(ACTIONS,('vertical','square')):
        x,m=probs(src/c/arm,model)
        good=m['evaluated'].astype(bool)
        assert np.array_equal(good,m['complete'])
        replace=np.where(good,x.argmax(1),first)
        av=[]
        for j in range(0,N,256):
            sl=slice(j,j+256);av.extend((x[sl]+f[sl]).argmax(1))
        av=np.asarray(av);np.testing.assert_array_equal(av[~good],first[~good])
        decisions[arm]=(replace,av);meta[arm]=m
        del x
    meta['first']=fm
    return first,score,decisions,meta

def anchor(model):
    rr,_=ordered(csvrows(ROOT/f'extensions/budget_starts/results/decisions_{model}.csv.gz'))
    def col(s,d=int):return np.asarray([d(r[s]) for r in rr])
    first=col('vertical_first_class');score=col('vertical_msp',float)
    picks=np.lexsort((ids,score))[:K]
    # The tie-breaking update is innocuous on the original test list.
    expected=np.sort(np.flatnonzero(col('vertical_requested')));np.testing.assert_array_equal(np.sort(picks),expected)
    decisions={arm:tuple(col('vertical_'+key+'_'+rule) for rule in RULES) for arm,key in zip(ACTIONS,('vertical','square'))}
    meta={a:{'complete':col('vertical_'+key+'_complete')} for a,key in zip(ACTIONS,('vertical','square'))}
    return first,score,decisions,meta

def resample(rank,diffs):
    rng=np.random.default_rng(SEED); out=[]
    for off in range(0,2000,20):
        w=np.stack([np.bincount(rng.integers(900,size=900),minlength=900) for _ in range(20)])
        o=w[:,y[rank]-100]
        before=np.cumsum(o,axis=1)-o
        q=np.minimum(o,np.maximum(K-before,0))
        assert (q.sum(1)==K).all()
        directed=q@diffs[rank]*100/N; random=w@diffs.reshape(900,40,-1).sum(1)*30/N
        out.extend(np.c_[directed,random])
    return np.array(out)

def evaluate(kind,b,model):
    first,score,d,m=anchor(model) if (kind,b)==('events',30000) else staged(kind,b,model)
    rank=np.lexsort((ids,score)); picks=rank[:K]; wanted=np.zeros(N,bool);wanted[picks]=True
    vals=np.column_stack([(d['square'][j]==y).astype(int)-(d['continue'][j]==y) for j in range(2)])
    point=np.r_[vals[picks].sum(0)*100/N,vals.sum(0)*30/N]
    boot=resample(rank,vals)
    ci=np.percentile(boot,[2.5,97.5],axis=0)
    if (kind,b)==('events',30000):
        old=csvrows(ROOT/'extensions/budget_starts/results/estimates.csv')
        for i,(metric,rule) in enumerate((x,r) for x in ('minus_continuation','expected_random_minus_continuation') for r in RULES):
            rr=[r for r in old if (r['model'],r['population'],r['start'],r['follow'],r['rule'],r['metric'])==(DISPLAY[MODELS.index(model)],'all','vertical','square',rule,metric)]
            assert len(rr)==1
            np.testing.assert_allclose(point[i],float(rr[0]['point']),atol=1e-10)
            # Published ties were broken by class then split hash for two models.
            np.testing.assert_allclose(ci[:,i],[float(rr[0]['whole_lo']),float(rr[0]['whole_hi'])],atol=.003)
    dname=f'{kind}{b}_{model}'
    np.save(RESULT/f'draws_{dname}.npy',boot)
    fields=['source_id','label','first','first_msp','requested']+[a+'_'+r for a in ACTIONS for r in RULES]+[a+'_complete' for a in ACTIONS]
    with gzip.open(RESULT/f'decisions_{dname}.csv.gz','wt',newline='') as h:
        w=csv.writer(h);w.writerow(fields);w.writerows(zip(ids,y,first,score,wanted.astype(int),*[x for a in ACTIONS for x in d[a]],*[m[a]['complete'] for a in ACTIONS]))
    timing={}
    for a,md in m.items():
        if 'start' not in md:continue
        obs=md['stop']>md['start'];times=np.where(obs,md['last_us']-md['first_us'],0)
        events=md['stop']-md['start']
        timing[a]={'complete_all':int(md['complete'].sum()),'complete_directed':int(md['complete'][picks].sum()),
                   'mean_events_observed_all':float(events.mean()),'median_events_observed_all':float(np.median(events)),
                   'mean_events_directed':float(events[picks].mean()),'mean_observed_span_directed_ms':float(times[picks].mean()/1000),
                   'n_multiview':int((md['views']>1).sum())}
    rows=[]
    for ix in range(4):
        alloc='directed' if ix<2 else 'random';rule=RULES[ix%2]
        rows.append(dict(window=kind,budget=b,model=model,allocation=alloc,rule=rule,point_pp=point[ix],whole_lo=ci[0,ix],whole_hi=ci[1,ix],first_accuracy=100*np.mean(first==y),
            square_complete_requested=int(m['square']['complete'][picks].sum()),continue_complete_requested=int(m['continue']['complete'][picks].sum()),
            per_requested_pp=point[ix]/.3))
    dump(RESULT/f'summary_{dname}.json',dict(rows=rows,timing=timing,bootstrap_seed=SEED,n=N,quota=K,bootstrap_draws=2000))
    print(dname,point,flush=True)

def main():
    for kind,b in opts:
        if (kind,b)!=('events',30000) and not all((SCRATCH/f'{kind}{b}'/c/'receipt.json').exists() for c in ('vertical','square')):
            raise FileNotFoundError(f'Missing score archives under {SCRATCH}/{kind}{b}')
        for model in MODELS:
            evaluate(kind,b,model)
    rr=[row for k,b in opts for model in MODELS for p in [RESULT/f'summary_{k}{b}_{model}.json'] if p.exists() for row in json.loads(p.read_text())['rows']]
    if rr:
        with (RESULT/'robustness.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rr[0].keys());w.writeheader();w.writerows(rr)
    if len(rr)==len(opts)*12:
        new=[r for r in rr if (r['window'],r['budget'])!=('events',30000) and r['allocation']=='directed']
        a=all(r['whole_lo']<=0 and r['whole_hi']<1 for r in new)
        base={(r['model'],r['rule']):r['point_pp'] for r in rr if r['window']=='events' and r['budget']==30000 and r['allocation']=='directed'}
        cells={(r['window'],r['budget'],r['rule']) for r in new if (r['window']=='time' and r['budget']>g['time30_us']) or (r['window']=='events' and r['budget']==g['bmax'] and r['budget']>30000)}
        triggers=[]
        for k,b,rule in sorted(cells):
            short={r['model']:r['point_pp'] for r in new if r['window']=='time' and r['budget']==g['time30_us'] and r['rule']==rule} if k=='time' and b!=g['time30_us'] else {mod:base[mod,rule] for mod in MODELS}
            supported=[r['model'] for r in new if (r['window'],r['budget'],r['rule'])==(k,b,rule) and r['whole_lo']>0 and r['point_pp']>short[r['model']]]
            if len(supported)>=2:triggers.append(dict(window=k,budget=b,rule=rule,models=supported))
        dump(RESULT/'scenario.json',dict(scenario='A' if a else 'B' if triggers else 'C',triggers=triggers,all_longer_and_equal_time_intervals_nonpositive_or_cross_and_upper_below_1=a))
if __name__=='__main__':main()
