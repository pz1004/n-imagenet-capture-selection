"""Matched-count and 30k-cap inference on the frozen vertical/square time blocks."""
from pathlib import Path
import sys, os, csv, json, hashlib, itertools
from contextlib import ExitStack
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('RECORDING_PUBLIC_ROOT',HERE.parents[2])).resolve()
BASE = ROOT/'extensions/block_study/blocks'
sys.path.insert(0, str(BASE))
import block_inference as original
import gpu_inputs as gpu
from config import SCRATCH, csvrows, dump, sha, rawfile, extract, window, recordings, MODELS
OUTPUT = Path(os.environ.get('RECORDING_CONTROL_SCORES', ROOT/'runs/recording-controls/count'))
BATCH = int(os.environ.get('CONTROL_BATCH', '24'))
def now(): return datetime.now(timezone.utc).isoformat()

def archives(budget):
    root = SCRATCH/f'time{budget}'
    source = {}
    for arm, cond in [('first','vertical'),('continue','vertical'),('square','square')]:
        p = root/cond/arm/'sources.csv'
        rec = json.loads((p.parents[1]/'receipt.json').read_text())
        assert sha(p) == rec['sha256'][arm+'/sources.csv']
        rr = csvrows(p)
        source[arm] = {r['source_id']:(int(r['start']),int(r['stop']),bool(int(r['evaluated']))) for r in rr}
        assert len(rr) == len(source[arm]) == 36000
    assert source['first'].keys() == source['continue'].keys() == source['square'].keys()
    return source

def need(rows,control,arm,k):
    a,b,valid = rows[arm][k]
    if not valid: return None
    desired = min(b-a,30000)
    if control == 'match':
        c,d,good = rows['square' if arm=='continue' else 'continue'][k]
        if not good: return None
        desired = min(b-a,d-c)
    if desired == b-a: return None
    assert 0 < desired < b-a
    return a,b,desired

def draw(ev, n, k, arm, budget, control, seed):
    key = f'count-control/{control}/{budget}/{arm}/{seed}/{k}'
    digest = hashlib.sha256(key.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], 'big'))
    ix = np.sort(rng.choice(len(ev), n, replace=False))
    return ev[ix]

def probs(logits):
    out = logits.astype(np.float64)
    out -= out.max(axis=1,keepdims=True)
    np.exp(out,out=out)
    return out/out.sum(axis=1,keepdims=True)

def evaluate(nets,batch):
    logits,multiview,nviews = original.evaluate(nets,batch)
    out = np.stack([probs(z) for z in logits])
    out[2,nviews>1] = multiview[nviews>1]
    assert np.allclose(out.sum(axis=-1),1,atol=2e-3)
    return out

def load_models():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    return gpu.models()

def run(nets,budget,control,arm):
    out = OUTPUT/f'{control}_{budget}_{arm}'
    out.mkdir(parents=True,exist_ok=True)
    final=out/'receipt.json'
    if final.exists():
        rec=json.loads(final.read_text())
        assert (rec['budget'],rec['control'],rec['arm'])==(budget,control,arm)
        assert all(sha(out/name)==digest for name,digest in rec['sha256'].items())
        return
    cond = 'square' if arm=='square' else 'vertical'
    rows = archives(budget)
    with ExitStack() as stack:
        f = stack.enter_context(rawfile(cond).open('rb',buffering=8<<20))
        z = stack.enter_context(ZipFile(f))
        truth,members = recordings(z)
        todo = [(k,entry,val) for k,entry in members.items() if k in truth and (val:=need(rows,control,arm,k)) is not None]
        seedlist = tuple(range(1,6)) if control=='match' else (1,)
        batch_sources = max(1,BATCH//len(seedlist))
        print('start',budget,control,arm,len(todo),now(),flush=True)
        # One sum per source, in an archive-ordered sparse matrix. Unchanged probabilities come from the verified raw replay.
        sourcefile = out/'sources.csv'
        with sourcefile.open('w',newline='') as ff:
            w=csv.writer(ff);w.writerow(['source_id','label','original','used'])
            w.writerows((k,truth[k],v[1]-v[0],v[2]) for k,_,v in todo)
        pointer=out/'completed.json'
        offset = json.loads(pointer.read_text())['rows'] if pointer.exists() else 0
        files=[out/f'{model}.npy' for model in MODELS]
        mats=[(np.lib.format.open_memmap(p,mode='w+',dtype='float32',shape=(len(todo),1000)) if offset==0 else np.load(p,mmap_mode='r+')) for p in files]
        def prepare(arg):
            k,blob,v=arg
            ev=extract(blob)
            a,b,n=v
            lo,hi,complete = window(ev,'time',budget,arm=='continue')
            assert (lo,hi)==(a,b) and (complete or arm=='first')
            return [original.features(draw(ev[a:b],n,k,arm,budget,control,s),k) for s in seedlist]
        pool=stack.enter_context(ThreadPoolExecutor(8)); ahead=stack.enter_context(ThreadPoolExecutor(1))
        def batches():
            for lo in range(offset,len(todo),batch_sources):
                group=todo[lo:lo+batch_sources]
                inputs=[(k,z.read(e),v) for k,e,v in group]
                batch=list(itertools.chain.from_iterable(pool.map(prepare,inputs)))
                yield lo,len(group),batch
        it=batches();future=ahead.submit(next,it,None)
        next_save=offset+768
        while (batch:=future.result()) is not None:
            future=ahead.submit(next,it,None)
            lo,size,frames=batch
            outp=evaluate(nets,frames).reshape(3,size,len(seedlist),1000).mean(2)
            for m,new in zip(mats,outp): m[lo:lo+size]=new
            if lo+size>=next_save or lo+size==len(todo):
                for m in mats:m.flush()
                dump(pointer,{'rows':lo+size})
                print('progress',budget,control,arm,lo+size,len(todo),now(),flush=True)
                next_save=lo+size+768
        expected = len(todo)
        for m in mats:
            assert len(m)==expected and np.isfinite(m).all() and np.allclose(m.sum(1),1,atol=.002)
        dump(out/'receipt.json',{'completed':now(),'budget':budget,'control':control,'arm':arm,'seeds':seedlist,'n_changed':len(todo),'sha256':{p.name:sha(p) for p in [sourcefile]+files}})
        print('finished',budget,control,arm,now(),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    stages=['cap:20000:'+a for a in ('first','continue','square')]+['match:'+str(b)+':'+a for b in (20000,11442) for a in ('continue','square')]
    p.add_argument('--jobs',nargs='+',choices=stages,default=stages,help='control:budget:arm')
    args=p.parse_args()
    jobs=args.jobs
    with torch.inference_mode():
        nets=load_models()
        for spec in jobs:
            control,budget,arm=spec.split(':')
            run(nets,int(budget),control,arm)
