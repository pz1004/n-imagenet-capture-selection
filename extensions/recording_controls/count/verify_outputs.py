"""Independently reconstruct all point estimates and verify a reproducible subset of bootstrap rows."""
from analyze import RESULT, ROOT, RULES, MODELS, N, K, id_index, prior, dump
import sys, csv, gzip, json, hashlib
from pathlib import Path
import numpy as np
def main():
    full = "--all-draws" in sys.argv
    results=list(csv.DictReader((RESULT/'all_contrasts.csv').open()))
    assert len(results)==80 and len({(x['control'],x['budget'],x['model'],x['allocation'],x['rule']) for x in results})==80
    report=[]
    rng=np.random.default_rng(2026113002)
    wanted={0,1,137,676,1999}
    draws={}
    for j in range(2000):
        labels=rng.integers(900,size=900)+100
        if j in wanted:draws[j]=labels
    for p in sorted(RESULT.glob('decisions_*.csv.gz')):
        key=p.name.removeprefix('decisions_').removesuffix('.csv.gz')
        with gzip.open(p,'rt') as fp: rr=list(csv.DictReader(fp))
        ids=np.array([r['source_id'] for r in rr]);y=np.array([int(r['label']) for r in rr])
        assert len(set(ids))==36000 and set(ids)==id_index.keys()
        pred=np.array([int(r['first']) for r in rr]); score=np.array([float(r['msp']) for r in rr])
        req=np.array([int(r['requested']) for r in rr],bool)
        scope=np.arange(N)
        C=np.array([[int(r['continue_'+a])==t for a in RULES] for r,t in zip(rr,y)])
        S=np.array([[int(r['square_'+a])==t for a in RULES] for r,t in zip(rr,y)])
        D=S.astype(float)-C
        def row(sub):
            ranking=np.lexsort((ids[sub],score[sub]));ask=sub[ranking[:K]]
            return np.r_[100*D[ask].sum(axis=0)/N,30*D[sub].mean(axis=0)]
        point=row(scope)
        assert np.array_equal(np.sort(np.lexsort((ids,score))[:K]),np.flatnonzero(req))
        records=json.loads((RESULT/f'summary_{key}.json').read_text())['contrasts']
        np.testing.assert_allclose(point,[r['gain'] for r in records],atol=1e-12)
        old=np.load(RESULT/f'draws_{key}.npy')
        np.testing.assert_array_equal(ids,prior.ids)
        if full:
            rebuilt=prior.resample(np.lexsort((ids,score)),D.astype(int))
            np.testing.assert_allclose(old,rebuilt,atol=1e-12)
        budget,control,model=key.split('_')
        raw=np.load(RESULT/f'draws_{budget}_raw_{model}.npy')
        ref=json.loads((RESULT/f'summary_{budget}_raw_{model}.json').read_text())['contrasts']
        np.testing.assert_allclose(point-np.array([r['gain'] for r in ref]),[r['change'] for r in records],atol=1e-12)
        np.testing.assert_allclose(np.percentile(old-raw,[2.5,97.5],axis=0),np.array([[r['change_lo'],r['change_hi']] for r in records]).T,atol=1e-12)
        for j,b in draws.items():
            # Materialize the sampled 900 classes and their 40 source rows, then rerank all 36,000 copies.
            sampled=np.concatenate([np.flatnonzero(y==cl) for cl in b])
            np.testing.assert_allclose(old[j],row(sampled),atol=1e-12)
        np.testing.assert_allclose(np.percentile(old,[2.5,97.5],axis=0),np.array([[r['lo'],r['hi']] for r in records]).T)
        for r in records:
            m=(r['budget'],r['model'],r['control'],r['allocation'],r['rule'])
            record=next(v for v in results if (int(v['budget']),v['model'],v['control'],v['allocation'],v['rule'])==m)
            assert abs(float(record['gain'])-r['gain'])<1e-10
        report.append(dict(dataset=key,rows=len(rr),paired=True,bootstrap_checks=sorted(wanted)))
    assert len(report)==20
    print(f'Verified {len(results)} paired contrasts from {len(report)} decision tables; {2000 if full else len(wanted)} draws per table.')
if __name__=='__main__':main()
