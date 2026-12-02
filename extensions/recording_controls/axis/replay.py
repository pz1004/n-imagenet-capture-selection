"""Recalculate each point estimate and all 2,000 paired class draws from source decisions."""
import argparse
import csv
import os
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('NIMAGENET_REPO_ROOT', HERE.parents[2])).resolve()
sys.path.insert(0,str(ROOT/'extensions/block_study/blocks'))
from summarize import ids, y, resample

def read(path):
    with path.open() as stream:return list(csv.DictReader(stream))

def verify(path):
    data=np.load(path)
    np.testing.assert_array_equal(data['source_id'],ids)
    np.testing.assert_array_equal(data['label'],y)
    first=data['first'];scores=data['first_msp']
    rank=np.lexsort((ids,scores))
    gate=np.zeros(len(y),bool);gate[rank[:10800]]=True
    np.testing.assert_array_equal(gate,data['request'])
    outcome=[]
    for arm,c in [('alternative','preferred_complete'),('same_axis','same_axis_complete'),('continuation','continuation_complete')]:
        pred=data[arm];ok=data[c].astype(bool)
        if not len(pred):continue
        assert len(ok)==len(y) and np.all(pred[~ok]==first[~ok,None])
        outcome.append(np.asarray(pred==y[:,None],int))
    candidate,same=outcome[:2]
    base=(first==y)[:,None]
    diffs=[candidate-same,same-base,candidate-base]
    if len(outcome)==3:
        diffs.extend([same-outcome[2],candidate-outcome[2]])
    indicators=np.column_stack(diffs)
    point=np.r_[indicators[gate].sum(0)*100/36000,indicators.sum(0)*30/36000]
    draws=resample(rank,indicators)
    np.testing.assert_array_equal(draws,data['boot_draws'])
    raw=read(path.with_suffix('.csv'))
    np.testing.assert_allclose(point,[float(row['estimate']) for row in raw],atol=1e-12)
    np.testing.assert_allclose(np.percentile(draws,[2.5,97.5],axis=0),[[float(row[k]) for row in raw] for k in ('lo','hi')],atol=1e-12)
    assert all(int(row['complete_same_axis'])==int(data['same_axis_complete'].sum()) and
               int(row['complete_requested_same_axis'])==int(data['same_axis_complete'][gate].sum()) for row in raw)
    return raw

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=HERE/'results')
    p.add_argument('--cell',help='optional start_window_model filename stem')
    args=p.parse_args()
    paths=[args.results/(args.cell+'.npz')] if args.cell else sorted(args.results.glob('*.npz'))
    if not args.cell:assert len(paths)==18
    rows=[r for path in paths for r in verify(path)]
    if not args.cell:
        merged=read(args.results/'all_contrasts.csv')
        primary=read(args.results/'primary_contrasts.csv')
        assert rows==merged and primary==[r for r in rows if r['contrast']=='preferred_minus_same_axis']
        assert len(primary)==72
    print(f'Verified {len(paths)} source tables, {len(rows)} estimates, endpoints and all paired draws.')
if __name__=='__main__': main()
