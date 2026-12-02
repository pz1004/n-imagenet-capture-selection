"""Independent checks of denominators, source matching and bootstrap estimates."""
from config import *
from datetime import datetime, timezone
N,K=36000,10800
g=json.loads((RESULT/'gate.json').read_text())
audit={}
for cond in ('vertical','horizontal','square'):
    rows=csvrows(RESULT/f'audit_{cond}.csv.gz')
    assert len(rows)==len(set(r['source_id'] for r in rows))==N
    audit[cond]={r['source_id']:r for r in rows}
assert audit['vertical'].keys()==audit['horizontal'].keys()==audit['square'].keys()
anomalies={c:[dict(source_id=r['source_id'],raw_events=int(r['n_total']),monotone_events=int(r['monotone_events']),until_us=int(r['monotone_span_us'])) for r in tab.values() if int(r['span_us'])<0] for c,tab in audit.items()}
checks=[]
for kind,b in [('events',30000),('events',60000),('time',g['time30_us']),('time',20000)]:
    if '--metadata' in sys.argv and (kind,b)!=('events',30000):
        for c,a,stem in [('vertical','first','prefix'),('vertical','continue','continuation'),('square','square','prefix')]:
            raw=csvrows(SCRATCH/f'{kind}{b}'/c/a/'sources.csv')
            for r in raw:
                u=audit[c][r['source_id']]
                p=f'{kind}{b}_{stem}_'
                assert int(r['raw_events'])==int(u['n_total']) and int(r['stop'])-int(r['start'])==int(u[p+'events']) and int(r['complete'])==int(u[p+'complete'])
                span=int(r['last_us'])-int(r['first_us'])
                if int(r['stop'])>int(r['start']): assert span==int(u[p+'span_us'])
    for model in MODELS:
        name=f'{kind}{b}_{model}'
        src=csvrows(RESULT/f'decisions_{name}.csv.gz');out=json.loads((RESULT/f'summary_{name}.json').read_text())['rows']
        assert len(src)==len(set(r['source_id'] for r in src))==N and {r['source_id'] for r in src}==audit['vertical'].keys()
        def get(k,d=int):return np.asarray([d(r[k]) for r in src])
        y=get('label');data=np.stack([get(k) for k in ('square_replacement','square_averaging','continue_replacement','continue_averaging')],axis=1)==y[:,None]
        diffs=data[:,:2].astype(np.int8)-data[:,2:]
        conf=get('first_msp',float);keys=get('source_id',str)
        rank=np.lexsort((keys,conf));inv=np.argsort(rank);mask=inv<K
        np.testing.assert_array_equal(mask,get('requested').astype(bool))
        expected=np.r_[diffs[mask].sum(0)*100/N,diffs.mean(0)*30]
        np.testing.assert_allclose([r['point_pp'] for r in out],expected,atol=1e-12,rtol=0)
        draws=np.load(RESULT/f'draws_{name}.npy')
        np.testing.assert_allclose(np.percentile(draws,[2.5,97.5],axis=0),[[r['whole_lo'] for r in out],[r['whole_hi'] for r in out]])
        rng=np.random.default_rng(2026113002)
        for j in range(32):
            sampled=(40*rng.integers(900,size=900)[:,None]+np.arange(40)).ravel()
            chosen=sampled[np.argpartition(inv[sampled],K-1)[:K]]
            trial=np.r_[100*diffs[chosen].sum(0)/N,30*diffs[sampled].sum(0)/N]
            np.testing.assert_allclose(draws[j],trial,rtol=0,atol=1e-13)
        if '--bootstrap' in sys.argv:
            from summarize import resample
            np.testing.assert_allclose(resample(rank,diffs),draws,rtol=0,atol=1e-11)
        checks.append(name)
print(f'Verified {len(checks)*4} policy estimates and intervals, {32*4*len(checks)} independent bootstrap values, and {N:,} paired sources.')
