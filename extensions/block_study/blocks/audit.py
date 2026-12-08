"""Raw event-length and spatial audits on paired predeclared photographs."""
from config import *
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
sys.path.insert(0,str(HERE.parent/'orientation'))
import runpy
_gradient=runpy.run_path(str(HERE.parent/'orientation'/'gradient.py'))
measure,FIELDS=_gradient['measure'],_gradient['FIELDS']

def run(cond):
    gate=json.loads((RESULT/'gate.json').read_text())
    ori=RESULT/f'orientation_{cond}.csv.gz'
    allp=RESULT/f'audit_{cond}.csv.gz'
    if ori.exists() and allp.exists(): return
    opts=[('events',b) for b in CANDIDATES]+[('time',b) for b in (gate['time30_us'],20000)]
    prev=original_tables()[cond]
    policy=set(np.load(HERE.parent/'orientation/results/selector_inputs_R34-Hist_policy.npz')['ids'])
    assert len(policy)==4500
    def one(item):
        k,blob,split=item
        ev=extract(blob); t=ev['t']; n=len(ev)
        assert n>0
        good=usable_ticks(ev); n_good=len(good)
        if split=='test': assert int(prev[k]['raw_events'])==n
        if split=='test' and n>=30000: assert (int(t[0]),int(t[29999]))==(int(prev[k]['first_us']),int(prev[k]['last_us']))
        data=[k,n,int(t[-1])-int(t[0]) if n==n_good else -1,n_good,int(good[-1])-int(good[0])]
        if split=='test':
            for kind,b in opts:
                for second in (False,True):
                    a,z,ok=window(ev,kind,b,second)
                    data += [int(ok),z-a,int(t[z-1])-int(t[a]) if z>a and z<=n_good else -1]
        dirs=[]
        for b in sorted({30000,gate['bmax']} - {None}):
            for second in ([False,True] if split=='test' and cond=='vertical' else [False]):
                a,z,_=window(ev,'events',b,second)
                dirs.append([k,split,'continue' if second else cond,b,*measure(ev[a:z])])
        return data if split=='test' else None,dirs
    with ExitStack() as s:
        z=s.enter_context(ZipFile(s.enter_context(rawfile(cond).open('rb',buffering=8<<20))))
        truth,entries=recordings(z)
        targets=[(k,i,'test' if k in truth else 'policy') for k,i in entries.items() if k in truth or (cond=='vertical' and k in policy)]
        o=csv.writer(s.enter_context(gzip.open(str(ori)+'.part','wt',newline='',compresslevel=1)))
        o.writerow(['source_id','split','action','budget',*FIELDS])
        w=csv.writer(s.enter_context(gzip.open(str(allp)+'.part','wt',newline='',compresslevel=1)))
        w.writerow(['source_id','n_total','span_us','monotone_events','monotone_span_us']+[f'{k}{b}_{p}_{m}' for k,b in opts for p in ('prefix','continuation') for m in ('complete','events','span_us')])
        pool=s.enter_context(ThreadPoolExecutor(8))
        for off in range(0,len(targets),48):
            for audit,orient in pool.map(one,[(k,z.read(i),s) for k,i,s in targets[off:off+48]]):
                if audit is not None: w.writerow(audit)
                o.writerows(orient)
            if off%4800==0: print(cond,off,flush=True)
    Path(str(allp)+'.part').replace(allp); Path(str(ori)+'.part').replace(ori)
    print('finished',cond,flush=True)

def summarize():
    gate=json.loads((RESULT/'gate.json').read_text())
    rows=[]; recordings_out=[]
    for c in ('vertical','square','horizontal'):
        rr=csvrows(RESULT/f'audit_{c}.csv.gz')
        assert len({r['source_id'] for r in rr})==len(rr)==36000
        keys=set(rr[0])
        for f in ('n_total','span_us'):
            v=np.array([int(r[f]) for r in rr]);v=v[v>=0]
            recordings_out.append([c,f,len(v),float(v.mean()),*np.percentile(v,[0,25,50,75,100])])
        for k in sorted(key[:-9] for key in keys if key.endswith('_complete')):
            ok=np.array([int(r[k+'_complete']) for r in rr],bool)
            counts=np.array([int(r[k+'_events']) for r in rr]);t=np.array([int(r[k+'_span_us']) for r in rr])
            measured=t>=0
            t_complete=t[ok]
            for scope,ix in [('observed',measured),('complete',ok & measured)]:
                span=float(np.median(t[ix])) if ix.any() else float('nan')
                rows.append([c,k,scope,len(ok),int(ok.sum()),int(ix.sum()),float(np.mean(counts[ix])) if ix.any() else None,float(np.median(counts[ix])) if ix.any() else None,span/1000,span/2000,span/50000])
    with (RESULT/'coverage.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['trajectory','window','span_population','n_total','n_complete','n_measured','mean_events','median_events','median_span_ms','median_period_pct','median_50ms_sides']);w.writerows(rows)
    with (RESULT/'recordings.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['trajectory','measure','n','mean','min','p25','median','p75','max']);w.writerows(recordings_out)
if __name__=='__main__':
    for cond in sys.argv[1:] or ('vertical','square','horizontal'): run(cond)
    if all((RESULT/f'audit_{c}.csv.gz').exists() for c in ('vertical','square','horizontal')): summarize()
