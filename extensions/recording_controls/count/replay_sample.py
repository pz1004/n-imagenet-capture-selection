"""Recompute archive-ordered production batches after results exist, including the five-seed probability average."""
from counts import OUTPUT,BATCH,MODELS,HERE,load_models,original,now
from config import rawfile,csvrows,dump,extract,usable_ticks
import hashlib,itertools
from zipfile import ZipFile
import numpy as np
import torch

def verify(stages):
    nets=load_models();checks=[]
    for stage in stages:
        folder=OUTPUT/stage
        if not (folder/'receipt.json').is_file(): raise FileNotFoundError(folder/'receipt.json')
        control,window,arm=folder.name.split('_');t=int(window)
        rr=csvrows(folder/'sources.csv')
        seeds=range(1,6) if control=='match' else [1]
        size=max(1,BATCH//len(seeds))
        cond='square' if arm=='square' else 'vertical'
        with ZipFile(rawfile(cond)) as z:
            entries={'/'.join([p.filename.split('/')[-2],p.filename.split('/')[-1][:-4]]):p for p in z.infolist() if p.filename.endswith('.npz')}
            for offset in (0,(len(rr)//(2*size))*size):
                sample=rr[offset:offset+size]
                batch=[]
                for r in sample:
                    k=r['source_id'];ev=extract(z.read(entries[k]));valid=usable_ticks(ev);start=int(valid[0])
                    lo=int(np.searchsorted(valid,start+(t if arm=='continue' else 0),side='left'))
                    hi=int(np.searchsorted(valid,start+(2*t if arm=='continue' else t),side='left'))
                    assert hi-lo==int(r['original'])>int(r['used'])
                    part=ev[lo:hi]
                    for s in seeds:
                        salt='/'.join(['count-control',control,window,arm,str(s),k])
                        g=np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(salt.encode()).digest()[:8],'big')))
                        mask=np.zeros(len(part),bool)
                        mask[g.choice(len(part),int(r['used']),replace=False)]=True
                        assert mask.sum()==int(r['used'])
                        batch.append(original.features(part[mask],k))
                logits,p,nv=original.evaluate(nets,batch)
                errors=[]
                for i,model in enumerate(MODELS):
                    z0=logits[i].astype(float)
                    a=np.exp(z0-z0.max(axis=1,keepdims=True));prob=a/a.sum(axis=1,keepdims=True)
                    if i==2:prob[nv>1]=p[nv>1]
                    pred=prob.reshape(len(sample),len(seeds),1000).mean(1).astype(np.float32)
                    saved=np.load(folder/f'{model}.npy',mmap_mode='r')[offset:offset+len(sample)]
                    e=float(abs(pred-saved).max())
                    np.testing.assert_allclose(saved,pred,atol=5e-6,rtol=1e-5)
                    np.testing.assert_array_equal(saved.argmax(1),pred.argmax(1))
                    errors.append(e)
                checks.append(dict(stage=folder.name,offset=offset,n_sources=len(sample),seed_count=len(seeds),class_prob_linf=errors))
    assert len(checks)==2*len(stages)
    name='score_replay.json' if len(stages)==7 else 'sampled_stages.json'
    dump(OUTPUT/name,dict(completed=now(),batches=checks))
if __name__=='__main__':
    import argparse
    all_stages=[f'cap_20000_{a}' for a in ('first','continue','square')]+[f'match_{t}_{a}' for t in (11442,20000) for a in ('continue','square')]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stages',nargs='+',choices=all_stages,default=all_stages)
    args=parser.parse_args()
    with torch.inference_mode():verify(args.stages)
