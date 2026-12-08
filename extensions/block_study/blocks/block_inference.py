"""Joint evaluation of three released networks on matched chronological blocks."""
from config import *
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import torch
import gpu_inputs as gpu
from PIL import Image

EXCEPTIONS=[]

def date(): return datetime.now(timezone.utc).isoformat()

def native_views(ev,source):
    if len(ev)<=70000: return [(0,len(ev))]
    starts=range(0,len(ev),70000)
    co=list(zip(starts[:-1],starts[1:]))
    if len(ev)-starts[-1]>35000: co.append((len(ev)-70000,len(ev)))
    if len(co)>2:
        seed=int.from_bytes(hashlib.sha256(('eventclip-native/'+source).encode()).digest()[:8],'big')
        co=[co[i] for i in np.random.default_rng(seed).choice(len(co),size=2,replace=False)]
    return co

def features(ev,source,active=(True,True,True)):
    # The two CNNs see the entire block. EventCLIP sees at most two native views.
    h=gpu.histogram(ev,source) if active[0] else None
    x,y,p=ev['x'],ev['y'],ev['p']
    d=None
    if active[1]:
        d=np.empty((2,224,224),np.float32)
    t=ev['t'].astype(np.float64)/1e6
    if active[1] and t[0]==t[-1]:
        # The released DiST normalizer assigns a 1us denominator to a constant timestamp.
        xx=(x*(224/640)).astype(np.int32);yy=(y*(224/480)).astype(np.int32)
        tensor=torch.from_numpy(np.column_stack((xx,yy,t,np.where(p,1,-1))))
        d=gpu.teacher_encoder()(tensor,height=224,width=224).numpy()
        assert np.isfinite(d).all()
        EXCEPTIONS.append(dict(source=source,encoder='native_dist_constant_tick',events=len(ev),first=int(ev['t'][0])))
    elif active[1]:
        idx=((x*(224/640)).astype(np.int32)+224*(y*(224/480)).astype(np.int32)+224*224*(~p).astype(np.int32))
        assert gpu.dist_library().encode_dist(idx,t,len(ev),d)==0
    dx=(int(x.max())+int(x.min())+1-640)//2;dy=(int(y.max())+int(y.min())+1-480)//2
    views=[]
    for a,b in native_views(ev,source):
        part=ev[a:b]
        try: views.append(gpu.resized(part,dx,dy))
        except AssertionError as exc:
            if exc.args!=(0,): raise
            # Every polarity bin can be discarded by the authors' 10-SD sparse-frame filter.
            # Invoke their actual NumPy rasterizer and retain its uint8 image exactly.
            evt=dict(x=part['x'].astype(int)-dx,y=part['y'].astype(int)-dy,p=np.where(part['p'],1,-1),t=part['t'].astype(float)/1e6)
            with np.errstate(invalid='ignore',divide='ignore'):
                frames=gpu.eventclip()[3](evt,shape=(480,640),N=70000,split_method='event_count',convert_method='event_histogram',grayscale=True,count_non_zero=False,background_mask=True)
            frame=frames[0];assert frame.dtype==np.uint8 and not np.any(frame)
            img=Image.fromarray(frame[:,:,0]).resize((298,224),Image.Resampling.BICUBIC).crop((37,0,261,224))
            views.append(np.asarray(img))
            EXCEPTIONS.append(dict(source=source,encoder='native_eventclip_sparse',events=len(part),first=int(part['t'][0])))
    return h,d,views

def evaluate(nets,frames):
    h,d,gr=zip(*frames)
    one=nets[0](torch.from_numpy(np.stack(h)).cuda()).float().cpu().numpy() if h[0] is not None else None
    two=nets[1](torch.from_numpy(np.stack(d)).to(device='cuda',memory_format=torch.channels_last)).float().cpu().numpy() if d[0] is not None else None
    nv=np.array([len(v) for v in gr]); mx=nv.max()
    padded=np.stack([np.stack(v+[v[-1]]*(mx-len(v))) for v in gr])
    x=gpu.normalize(padded)
    mask=torch.from_numpy(nv[:,None]>np.arange(mx)[None,:]).cuda()
    outputs=nets[2]({'img':x,'valid_mask':mask})
    three=outputs['logits'].float().cpu().numpy()
    assert all(np.isfinite(a).all() for a in (one,two,three) if a is not None)
    return [one,two,three],outputs['probs'].float().cpu().numpy(),nv

def parity(nets,truth,srcs,z,cond):
    table_name='first' if cond=='vertical' else 'square'
    expected=[]
    for ref in gpu.reference_dirs():
        path=ref/table_name
        rr=csvrows(path/'predictions.csv'); logits=np.load(path/'logits.npy',mmap_mode='r')
        expected.append(({r['source_id']:i for i,r in enumerate(rr)},logits))
    target=list(srcs)[:10]
    prepared=[];chosen=[]
    for k,i in target:
        ev=extract(z.read(i))
        if len(ev)<30000: continue
        chosen.append(k); prepared.append(features(ev[:30000],k))
    assert chosen
    out,_,_=evaluate(nets,prepared)
    diffs=[]
    for j,(ix,mat) in enumerate(expected):
        v=mat[[ix[k] for k in chosen]]
        md=float(np.abs(out[j]-v).max())
        assert md<(.16 if j==2 else .05),(j,md)
        assert np.array_equal(v.argmax(1),out[j].argmax(1)),(cond,j)
        diffs.append(md)
    return dict(source_ids=chosen,max_logit_abs_diff=diffs)

def run(nets,cond,kind,b):
    actions=('first','continue') if cond=='vertical' else ('square',)
    active={a:((False,a=='continue',True) if kind=='hash' else (True,True,True)) for a in actions}
    folder=SCRATCH/f'{kind}{b}'/cond; folder.mkdir(exist_ok=True,parents=True)
    receipt=folder/'receipt.json'
    if receipt.exists(): return
    EXCEPTIONS.clear()
    with rawfile(cond).open('rb',buffering=8<<20) as fp, ZipFile(fp) as z:
        truth,entries=recordings(z)
        group=[(k,i) for k,i in entries.items() if k in truth]
        N=len(group); assert N==36000
        check=parity(nets,truth,group,z,cond)
        print('parity',cond,kind,b,check['max_logit_abs_diff'],date(),flush=True)
        outputs={a:np.full((3,N,1000),np.nan,np.float32) for a in actions}
        probs={a:[] for a in actions};metadata={a:[] for a in actions}
        def prep(item):
            k,blob=item; ev=extract(blob); t=ev['t']; assert len(ev)
            task=[]
            for a in actions:
                if kind=='hash':
                    # Original hash placement is retrospective and uses the entire recording length.
                    size=min(len(ev),b)
                    v=int.from_bytes(hashlib.sha256(('crop/'+k).encode()).digest()[:8],'big')
                    off=(v*(len(ev)-size+1))>>64
                    i=off+size if a=='continue' else off
                    j=min(i+b,len(ev));complete=(j-i==b)
                else:
                    i,j,complete=window(ev,kind,b,a=='continue')
                valid=complete or a=='first' or (kind=='hash' and a=='square')
                assert not valid or j>i
                meta=[k,truth[k],len(ev),i,j,int(t[i]) if j>i else -1,int(t[j-1]) if j>i else -1,int(complete),int(valid)]
                task.append((a,meta,features(ev[i:j],k,active[a]) if valid else None))
            return task
        with ThreadPoolExecutor(11) as pool,ThreadPoolExecutor(1) as ahead:
            def batches():
                for i in range(0,N,32):
                    chunk=group[i:i+32]
                    yield i,list(pool.map(prep,((k,z.read(e)) for k,e in chunk)))
            seq=batches();future=ahead.submit(next,seq,None)
            while (batch:=future.result()) is not None:
                future=ahead.submit(next,seq,None)
                i,rows=batch
                for j,a in enumerate(actions):
                    m=[(r[j][1],r[j][2]) for r in rows]
                    use=[k for k,(meta,fr) in enumerate(m) if fr is not None]
                    views=np.zeros(len(m),int)
                    if use:
                        outs,p,v=evaluate(nets,[m[k][1] for k in use])
                        pos=i+np.array(use)
                        for j2,x in enumerate(outs):
                            if x is not None: outputs[a][j2,pos,:]=x
                        views[use]=v
                        for row,vec in zip(pos[v>1],p[v>1]):
                            probs[a].append((row,vec.copy()))
                    metadata[a].extend([meta+[int(nv)] for (meta,_),nv in zip(m,views)])
                if i%3200==0: print(cond,kind,b,i,date(),flush=True)
        for a in actions:
            base=folder/a;base.mkdir(exist_ok=True)
            assert len(metadata[a])==N
            with (base/'sources.csv').open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['source_id','label','raw_events','start','stop','first_us','last_us','complete','evaluated','views']);w.writerows(metadata[a])
            for j,name in enumerate(MODELS):
                if active[a][j]: np.save(base/f'{name}.npy',outputs[a][j])
            np.savez(base/'native_multiview.npz',row=np.array([i for i,p in probs[a]],int),probs=np.asarray([p for i,p in probs[a]],np.float32).reshape(-1,1000))
        dump(receipt,dict(finished_utc=date(),cond=cond,kind=kind,budget=b,parity=check,n=N,encoder_exceptions=EXCEPTIONS,sha256={str(f.relative_to(folder)):sha(f) for f in folder.glob('*/*') if f.is_file()}))
        print('finished',folder,date(),flush=True)

@torch.inference_mode()
def main():
    g=json.loads((RESULT/'gate.json').read_text())
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    nets=gpu.models()
    stages=[('events',b) for b in sorted({60000,g['bmax']} - {None,30000})]+[('time',b) for b in (g['time30_us'],20000)]
    if '--hash' in sys.argv: stages=[('hash',30000)]
    for kind,b in stages:
        for cond in ('vertical','square'): run(nets,cond,kind,b)
