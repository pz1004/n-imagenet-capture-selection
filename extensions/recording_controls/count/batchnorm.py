"""Re-estimate running BN moments on 4,500 unlabeled prefixes; evaluate released and recalibrated ResNet-34s."""
from counts import ROOT,HERE,OUTPUT,now,probs
import sys, csv, json, hashlib, os, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from zipfile import ZipFile
import numpy as np
import torch
import ctypes
from config import CHECK, SPLIT, csvrows, dump, sha, rawfile, extract, window, recordings
from regeneration.infer import classifier
from extensions.dist.regenerate import build_encoder, model as dist_model

import importlib.util
_upstream=Path(os.environ.get("NIMAGENET_SRC",ROOT/"inputs/N-ImageNet"))
_native_spec=importlib.util.spec_from_file_location("r34_native_imagenet",_upstream/"real_cnn_model/data/imagenet.py")
_native=importlib.util.module_from_spec(_native_spec)
_native_spec.loader.exec_module(_native)
reshape_then_acc_adj_sort=_native.reshape_then_acc_adj_sort
NAMES=('histogram','timestamp','r34dist')
BATCH=20
_compiled=tempfile.TemporaryDirectory(prefix='r34-dist-')
LIB=build_encoder(Path(_compiled.name))
def networks():
    registry={r['condition_or_model']:r for r in csvrows(ROOT/'data/input_releases.csv') if (r['model_set'],r['kind'])==('full','checkpoint')}
    nets=[]
    for name in NAMES[:2]:
        weight=Path(os.environ.get(name.upper()+'_WEIGHTS',ROOT/'inputs'/f'{name}.tar'))
        nets.append(classifier(weight,name,registry[name],1000,'cuda'))
    p=Path(os.environ.get('R34_DIST_WEIGHTS',ROOT/'inputs/r34dist.tar'))
    assert sha(p)==json.loads((ROOT/'extensions/dist/provenance.json').read_text())['checkpoint_sha256']
    return nets+[dist_model(p).cuda().eval()]

def features(block):
    t=block['t'].astype(np.int64)
    x=(block['x']*(224/640)).astype(np.int32)
    y=(block['y']*(224/480)).astype(np.int32)
    position=x+224*y+(~block['p']).astype(np.int32)*224**2
    shape=(2,224,224)
    h=np.bincount(position,minlength=2*224**2).astype(np.float32).reshape(shape)
    ts=np.zeros(2*224**2,np.float32)
    if t[-1]>t[0]:
        np.maximum.at(ts,position,(t-t[0])/(t[-1]-t[0]))
        d=np.empty(shape,np.float32)
        assert LIB.encode_dist(position,t.astype(np.float64)/1e6,len(t),d)==0
    else:
        args=torch.from_numpy(np.column_stack((x,y,t.astype(np.float64)/1e6,np.where(block['p'],1,-1))))
        # This upstream R34 implementation lacks the ConvNeXt epsilon guard.
        d=reshape_then_acc_adj_sort(args,height=224,width=224).numpy()
    assert np.isfinite(d).all()
    return h,ts.reshape(shape),d

def adaptation_ids():
    cal=[r for r in csvrows(SPLIT) if r['split']=='calibration']
    cal.sort(key=lambda r:(int(r['label']),hashlib.sha256(('split/'+r['source_id']).encode()).digest()[:8],r['source_id']))
    keys=[r['source_id'] for i,r in enumerate(cal) if i%10<5]
    assert len(set(keys))==4500
    return sorted(keys,key=lambda k:hashlib.sha256(('bn-order/'+k).encode()).digest())

def calibrate(cond):
    path=OUTPUT/'bn'/cond;path.mkdir(parents=True,exist_ok=True)
    models=networks()
    for net in models:
        net.requires_grad_(False)
        for layer in net.modules():
            if isinstance(layer,torch.nn.BatchNorm2d):
                layer.reset_running_stats()
                layer.momentum=None
                layer.train()
    ids=adaptation_ids()
    with ExitStack() as stack:
        fp=stack.enter_context(rawfile(cond).open('rb',buffering=8<<20));z=stack.enter_context(ZipFile(fp))
        _,entries=recordings(z); pool=stack.enter_context(ThreadPoolExecutor(8));ahead=stack.enter_context(ThreadPoolExecutor(1))
        def prepare(blob):
            ev=extract(blob)
            a,b,_=window(ev,'time',20000,False)
            return features(ev[a:b])
        def batches():
            for i in range(0,len(ids),BATCH):
                yield i,list(pool.map(prepare,[z.read(entries[k]) for k in ids[i:i+BATCH]]))
        it=batches();future=ahead.submit(next,it,None)
        while (batch:=future.result()) is not None:
            future=ahead.submit(next,it,None)
            i,fr=batch
            assert len(fr)==BATCH
            for net,data in zip(models,zip(*fr)):
                net(torch.from_numpy(np.stack(data)).cuda())
            if i%1000==0:print('calibration',cond,i,now(),flush=True)
    for net,name in zip(models,NAMES):
        buffers={k:v.cpu().clone() for k,v in net.named_buffers() if k.endswith(('num_batches_tracked','running_mean','running_var'))}
        assert all(np.isfinite(v.numpy()).all() for v in buffers.values())
        assert all(int(v)==225 for k,v in buffers.items() if k.endswith('num_batches_tracked'))
        torch.save(buffers,path/f'{name}.pt')
    dump(path/'fit.json',{'condition':cond,'n':len(ids),'batch_size':BATCH,'n_batches':225,'source_order_sha256':hashlib.sha256(('\n'.join(ids)+'\n').encode()).hexdigest(),
                         'completed':now(),'sha256':{p.name:sha(p) for p in path.glob('*.pt')}})

def score(cond):
    path=OUTPUT/'bn'/cond
    if (path/'test.json').exists(): return
    receipt=json.loads((path/'fit.json').read_text())
    names= ('square',) if cond=='square' else ('first','continue')
    raw=networks(); adapted=networks()
    for net,name in zip(adapted,NAMES):
        p=path/f'{name}.pt'; assert sha(p)==receipt['sha256'][p.name]
        stats=torch.load(p,map_location='cuda',weights_only=True)
        with torch.no_grad():
            for key,buffer in net.named_buffers(): buffer.copy_(stats[key])
        net.eval()
    with ExitStack() as stack:
        fp=stack.enter_context(rawfile(cond).open('rb',buffering=8<<20)); z=stack.enter_context(ZipFile(fp))
        truth,entries=recordings(z);group=[(k,e) for k,e in entries.items() if k in truth]
        assert len(group)==len(truth)==36000
        mats={}; writers={}
        for arm in names:
            out=path/arm;out.mkdir(exist_ok=True)
            for state in ('bn','released'):
                for model in NAMES:
                    if state=='released' and model=='histogram':continue
                    mats[arm,state,model]=np.lib.format.open_memmap(out/f'{state}_{model}.npy',mode='w+',dtype='float32',shape=(36000,1000))
            writers[arm]=csv.writer(stack.enter_context((out/'sources.csv').open('w',newline='')))
            writers[arm].writerow(('source_id','label','valid','events'))
        pool=stack.enter_context(ThreadPoolExecutor(8));ahead=stack.enter_context(ThreadPoolExecutor(1))
        def prep(blob):
            ev=extract(blob); result=[]
            for arm in names:
                a,b,ok=window(ev,'time',20000,arm=='continue')
                result.append((features(ev[a:b]) if ok or arm=='first' else None,b-a))
            return result
        def batches():
            for lo in range(0,len(group),BATCH):
                batch=group[lo:lo+BATCH]
                yield lo,batch,list(pool.map(prep,[z.read(e) for _,e in batch]))
        it=batches();future=ahead.submit(next,it,None)
        while (batch:=future.result()) is not None:
            future=ahead.submit(next,it,None)
            lo,sub,results=batch
            for j,arm in enumerate(names):
                index=[i for i,f in enumerate(results) if f[j][0] is not None]
                writers[arm].writerows((k,truth[k],int(f[j][0] is not None),f[j][1]) for (k,e),f in zip(sub,results))
                for i,model in enumerate(NAMES):
                    device_input=torch.from_numpy(np.stack([results[idx][j][0][i] for idx in index])).cuda() if index else None
                    for state,net in [('released',raw[i]),('bn',adapted[i])]:
                        if state=='released' and model=='histogram':continue
                        v=np.full((len(sub),1000),np.nan,np.float32)
                        if index:
                            out=net(device_input).cpu().numpy()
                            assert np.isfinite(out).all()
                            v[index]=out
                        mats[arm,state,model][lo:lo+len(sub)]=v
            if lo%1000==0:print('score',cond,lo,now(),flush=True)
        for mat in mats.values():mat.flush()
    dump(path/'test.json',{'n':36000,'completed':now(),'sha256':{str(p.relative_to(path)):sha(p) for arm in names for p in (path/arm).iterdir()}})

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    with torch.inference_mode():
        for cond in ('vertical','square'):
            if not (OUTPUT/'bn'/cond/'fit.json').exists(): calibrate(cond)
            score(cond)
