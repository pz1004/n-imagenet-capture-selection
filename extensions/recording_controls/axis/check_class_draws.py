"""Independent source-level replay, explicit duplicate-class reranking and coverage checks."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def main():
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--results',type=Path,default=HERE/'results')
    cli.add_argument('--output',type=Path)
    opt=cli.parse_args();out=opt.results
    cols=['preferred_minus_same_axis','same_axis_minus_stop','preferred_minus_stop','same_axis_minus_continuation','preferred_minus_continuation']
    checks={}
    y0=None
    for path in sorted(out.glob('*.npz')):
        z=np.load(path)
        ids=z['source_id'];y=z['label'];first=z['first'];msp=z['first_msp'];gate=z['request'];alt=z['alternative'];axis=z['same_axis'];cont=z['continuation']; draws=z['boot_draws']
        assert len(np.unique(ids))==36000 and np.array_equal(np.unique(y,return_counts=True)[1],np.full(900,40))
        assert not np.any(alt[~z['preferred_complete']]!=first[~z['preferred_complete'],None])
        assert not np.any(axis[~z['same_axis_complete']]!=first[~z['same_axis_complete'],None])
        if len(cont):
            assert not np.any(cont[~z['continuation_complete']]!=first[~z['continuation_complete'],None])
        if y0 is not None:np.testing.assert_array_equal(ids,y0)
        y0=ids
        rng=np.random.default_rng(2026113002)
        def replay(ix):
            expanded=ix[np.lexsort((ids[ix],msp[ix]))]
            request=expanded[:10800]
            def calc(sample,scale):
                a=alt[sample]==y[sample,None];v=axis[sample]==y[sample,None];b=first[sample,None]==y[sample,None]
                c=cont[sample]==y[sample,None] if len(cont) else None
                def gain(u,v):return (u.sum(axis=0)-v.sum(axis=0))*scale
                contrasts=[gain(a,v),gain(v,b),gain(a,b)]
                if len(cont):contrasts.extend([gain(v,c),gain(a,c)])
                return np.concatenate(contrasts)
            return np.r_[calc(request,100/36000),calc(ix,30/36000)]
        point=replay(np.arange(36000))
        rows=read(path.with_suffix('.csv'))
        assert len(rows)==len(point)
        np.testing.assert_allclose(point,[float(r['estimate']) for r in rows],atol=1e-12)
        expected=np.percentile(draws,[2.5,97.5],axis=0)
        np.testing.assert_allclose(expected,np.array([[float(r[k]) for r in rows] for k in ['lo','hi']]),atol=1e-12)
        uniq=np.unique(y)
        grouped=np.stack([np.flatnonzero(y==k) for k in uniq])
        for i in range(12):
            shuffled=grouped[rng.choice(len(uniq),size=len(uniq),replace=True)].ravel()
            np.testing.assert_allclose(draws[i],replay(shuffled),atol=1e-12)
        assert int(rows[0]['complete_requested_same_axis'])==int(z['same_axis_complete'][gate].sum())
        checks[path.stem]=dict(bootstrap_shape=list(draws.shape),explicit_duplicate_class_draws=12,first_correct=int((first==y).sum()),
                               all_axis_complete=int(z['same_axis_complete'].sum()),directed_requests=int(gate.sum()),source_sha256=sha(path))
    assert len(checks)==18
    primary=read(out/'primary_contrasts.csv')
    assert len(primary)==72
    if opt.output:opt.output.write_text(json.dumps(dict(cells=len(primary),runs=checks),indent=2)+'\n')
    print(f'Confirmed {len(primary)} contrasts and 12 explicit duplicate-class bootstrap cohorts per source table.')
if __name__=='__main__':main()
