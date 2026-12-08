"""Verify original inference batches, including short-recording and multiview examples where available."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
import infer_axis as axis

@torch.inference_mode()
def run(args):
    nets=axis.models()
    results=[]
    for condition in args.conditions:
        cd=axis.SCRATCH/condition
        windows=[w for w in axis.BUDGETS if (cd/w/'receipt.json').exists()]
        if not windows:raise ValueError(f'Scores unavailable for {condition}')
        raw_condition='horizontal' if condition=='horizontal_continue' else condition
        raw_path=axis.config.rawfile(raw_condition)
        if args.hash_archives:assert axis.config.sha(raw_path)==axis.REGISTRY[raw_condition]['sha256']
        batch=16 if condition=='horizontal_continue' else 24
        with raw_path.open('rb',buffering=8 << 20) as fp,ZipFile(fp) as z:
            truth,entries=axis.config.recordings(z)
            for w in windows:
                src=cd/w
                rec=json.loads((src/'receipt.json').read_text())
                assert rec['archive_sha256']==axis.REGISTRY[raw_condition]['sha256']
                with (src/'sources.csv').open() as f:rr=list(csv.DictReader(f))
                assert len(rr)==len(truth)==36000
                extra=np.load(src/'native_multiview.npz')
                mult={r:p for r,p in zip(extra['row'],extra['probs'])}
                matrices=[np.load(src/(m+'.npy'),mmap_mode='r') for m in axis.config.MODELS]
                errors=np.zeros(3);multi_drift=0.;n=0;multi_n=0
                offsets={0,len(rr)//(2*batch)*batch}
                for predicate in (lambda r: int(r['views'])>1,lambda r:int(r['complete'])==0):
                    index=next((j for j,row in enumerate(rr) if predicate(row)),None)
                    if index is not None: offsets.add(index//batch*batch)
                for offset in sorted(offsets):
                    pos=[];frames=[]
                    for j,r in enumerate(rr[offset:offset+batch]):
                        k=r['source_id']
                        assert int(r['label'])==truth[k]
                        ev=axis.config.extract(z.read(entries[k]))
                        a,b,ok=axis.config.window(ev,*axis.BUDGETS[w],condition=='horizontal_continue')
                        assert [a,b,int(ok)]==[int(r[t]) for t in ['start','stop','complete']]
                        if int(r['evaluated']):
                            pos.append(offset+j);frames.append(axis.replay.features(ev[a:b],k))
                    if not frames: continue
                    got,prob,v=axis.replay.evaluate(nets,frames)
                    ix=np.array(pos)
                    for j,source in enumerate(matrices):
                        original=source[ix];drift=np.abs(original-got[j]).max(axis=1)
                        errors[j]=max(errors[j],float(drift.max()))
                        delta=original.max(1)-original[np.arange(len(ix)),got[j].argmax(1)]
                        assert np.all(delta<=2*drift+1e-4)
                    for j in np.flatnonzero(v>1):
                        drift=float(abs(prob[j]-mult[ix[j]]).max());multi_drift=max(multi_drift,drift);multi_n+=1
                    n+=len(pos)
                assert np.all(errors < [0.05,0.05,0.16]) and multi_drift<0.003,(condition,w,errors,multi_drift)
                results.append(dict(condition=condition,window=w,rows=n,max_logit_drift=errors.tolist(),
                                    multi_view_rows=multi_n,max_probability_drift=multi_drift))
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('conditions',nargs='*',default=['variant1','variant2','horizontal','horizontal_continue'])
    p.add_argument('--hash-archives',action='store_true')
    p.add_argument('--output',type=Path)
    args=p.parse_args();s=json.dumps(run(args),indent=2)+'\n'
    if args.output:args.output.write_text(s)
    print(s)
