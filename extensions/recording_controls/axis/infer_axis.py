"""Infer same-axis recording prefixes in archive order with the frozen block encoders."""
from pathlib import Path
import csv
import gzip
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("NIMAGENET_REPO_ROOT", HERE.parents[2])).resolve()
sys.path.insert(0, str(ROOT / "extensions/block_study/blocks"))
import block_inference as replay
import gpu_inputs as gpu
import config

SCRATCH = Path(os.environ.get("RECORDING_CONTROL_SCRATCH", ROOT/"runs/recording-controls")) / "axis"
REGISTRY = config.INPUTS
BUDGETS = {"time20000": ("time", 20000), "events30000": ("events", 30000), "time11442": ("time", 11442)}
FIELDS = ["source_id","label","raw_events","start","stop","first_us","last_us","complete","evaluated","views"]
BATCH = int(os.environ.get("AXIS_BATCH", "24"))


def checked_inputs(condition):
    spec = REGISTRY["horizontal" if condition == "horizontal_continue" else condition]
    path = config.RAW / spec["filename"]
    assert path.stat().st_size == spec["size_bytes"]
    with path.open("rb",buffering=8 << 20) as handle:
        import hashlib
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    assert digest == spec["sha256"]
    return path, digest


def models():
    pins=json.loads((config.RESULT/'input_identity.json').read_text())['sha256']
    for model,(_,filename) in gpu.WEIGHTS.items():
        assert config.sha(gpu.checkpoint(model))==pins[filename]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    return gpu.models()


def run(nets, condition, windows):
    folder = SCRATCH / condition
    folder.mkdir(parents=True,exist_ok=True)
    windows = [w for w in windows if not (folder/w/'receipt.json').is_file()]
    if not windows: return
    path, sha = checked_inputs(condition)
    print("input hash verified",condition,replay.date(),flush=True)
    replay.EXCEPTIONS.clear()
    with path.open('rb', buffering=8 << 20) as handle, ZipFile(handle) as archive:
        labels, entries = config.recordings(archive)
        src = [(key,e) for key,e in entries.items() if key in labels]
        assert len(src) == 36000 and len(set(labels)) == len(src)
        n = len(src)
        arrays = {w:np.full((3,n,1000),np.nan,np.float32) for w in windows}
        rows = {w:[] for w in windows}
        multi = {w:[] for w in windows}
        def prep(item):
            key, blob = item
            ev = config.extract(blob)
            assert len(ev) > 0
            records = {}
            for w in windows:
                kind, b = BUDGETS[w]
                lo, hi, complete = config.window(ev,kind,b,condition == "horizontal_continue")
                # A starting block is always evaluated. A short follow-up falls back.
                valid = complete or condition == "horizontal"
                assert (lo == 0 or condition == "horizontal_continue") and (not valid or hi > lo)
                info = [key,labels[key],len(ev),lo,hi,int(ev['t'][lo]) if hi>lo else -1,
                        int(ev['t'][hi-1]) if hi>lo else -1,int(complete),int(valid)]
                records[w] = (info, replay.features(ev[lo:hi],key) if valid else None)
            return records
        with ThreadPoolExecutor(9) as workers, ThreadPoolExecutor(1) as ahead:
            def batches():
                for lo in range(0,n,BATCH):
                    yield lo,list(workers.map(prep,((key,archive.read(e)) for key,e in src[lo:lo+BATCH])))
            seq=batches()
            future=ahead.submit(next,seq,None)
            while (batch:=future.result()) is not None:
                future=ahead.submit(next,seq,None)
                lo,chunk=batch
                for w in windows:
                    infos, features = zip(*(r[w] for r in chunk))
                    good = np.array([j for j,fr in enumerate(features) if fr is not None],int)
                    views = np.zeros(len(chunk),int)
                    if len(good):
                        outs,pr,v = replay.evaluate(nets,[features[i] for i in good])
                        pos=lo+good
                        for k,out in enumerate(outs):
                            arrays[w][k, pos, :] = out
                        views[good] = v
                        multi[w].extend((ix,p.copy()) for ix,p in zip(pos[v>1],pr[v>1]))
                    rows[w].extend(info+[int(nv)] for info,nv in zip(infos,views))
                if lo % (100*BATCH) == 0:
                    print(condition,windows,lo,replay.date(),flush=True)
        for w in windows:
            base=folder/w
            base.mkdir(exist_ok=True)
            with (base/'sources.csv').open('w',newline='') as f:
                wr=csv.writer(f);wr.writerow(FIELDS);wr.writerows(rows[w])
            for j,name in enumerate(config.MODELS):
                np.save(base/(name+'.npy'),arrays[w][j])
            np.savez(base/'native_multiview.npz',row=np.array([i for i,p in multi[w]],int),
                     probs=np.array([p for i,p in multi[w]],np.float32).reshape(-1,1000))
            config.dump(base/'receipt.json',dict(condition=condition,budget=w,archive_sha256=sha,
                        test_sources=n,finished=replay.date(),encoder_exceptions=replay.EXCEPTIONS,
                        sha256={f.name:config.sha(f) for f in base.iterdir() if f.suffix in ('.npy','.csv','.npz')}))
            print("finished",condition,w,replay.date(),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('conditions',nargs='*',default=['variant1','horizontal','variant2'])
    p.add_argument('--windows',nargs='+',choices=list(BUDGETS),default=list(BUDGETS))
    args=p.parse_args()
    with torch.inference_mode():
        nets=models()
        for c in args.conditions:
            run(nets,c,[w for w in args.windows if c not in ('horizontal','horizontal_continue') or w!='events30000'])
