"""Check input identities, chronological pair lengths and native ResNet features without outcome selection."""
from counts import ROOT,HERE,OUTPUT, archives,need,draw,now
from pathlib import Path
import batchnorm as bn
import config
import sys,numpy as np,torch,hashlib,json
from zipfile import ZipFile
from config import SPLIT, rawfile, csvrows, sha, extract, window, dump
def main():
    torch.set_num_threads(1)
    record=dict(started=now(),inputs={},controls={},features=[],adaptation=[])
    for path,digest in [(SPLIT,'97543b377f4e606bd7984767e6e5436fe509a8585f5f556f68e7a481f965bb01'),
                        (config.CHECK/'class_map.csv','8e51451f7d596d33b4a6d06de7c91a2493efff1b6feb75d4f745a0c7499dd346')]:
        assert sha(path)==digest;record['inputs'][path.name]=digest
    man=csvrows(SPLIT)
    test={r['source_id'] for r in man if r['split']=='test'}
    adapt=bn.adaptation_ids()
    assert len(adapt)==4500 and not set(adapt)&test
    record['adaptation']={'count':len(adapt),'overlap_with_test':0,'source_order_sha256':hashlib.sha256(('\n'.join(adapt)+'\n').encode()).hexdigest()}
    import os
    from gpu_inputs import checkpoint
    weight_paths={m:checkpoint(m) for m in ('histogram','convnext','eventclip','clip')}
    weight_paths.update(timestamp=Path(os.environ.get('TIMESTAMP_WEIGHTS',ROOT/'inputs/timestamp.tar')),
                        r34dist=Path(os.environ.get('R34_DIST_WEIGHTS',ROOT/'inputs/r34dist.tar')))
    expected={
        'histogram':'be0191be61aa77b0ecee98147a0a8212279d9a259f5c0e5b4926a9a573d520c6',
        'timestamp':'8ed1e57df046a8a824317314c19a4a9d21ee91694eff9a5ae93cd818a27a8ca4',
        'r34dist':'d02ae5621e9a5b03ecce6e4cfef877e745e1edf8a57c541879a059b83fa5c41d',
        'convnext':'675d87cb751fb5ee00b7f5f5a1653ead89d99bd2df5cf08eb1070ae74bbe3102',
        'eventclip':'e6cf3567c299703cf59cea39163b0ef9d1018300eec718cd92d57fc1aa393ebb',
        'clip':'5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'}
    actual={m:sha(path) for m,path in weight_paths.items()}
    assert actual==expected
    record['checkpoint_sha256']=actual
    for c in ('vertical','square'):
        p=rawfile(c);h=sha(p)
        assert h==config.INPUTS[c]['sha256'];record['inputs'][p.name]=h
        with p.open('rb',buffering=8<<20) as fp,ZipFile(fp) as z:
            _,members=config.recordings(z)
            take=sorted(test,key=lambda k:hashlib.sha256(('native-probe/'+k).encode()).digest())[:8]
            for k in take:
                ev=extract(z.read(members[k]))
                for arm in (('first','continue') if c=='vertical' else ('square',)):
                    a,b,ok=window(ev,'time',20000,arm=='continue')
                    if b<=a:continue
                    chunk=ev[a:b]
                    x=(chunk['x']*(224/640)).astype(np.int32);y=(chunk['y']*(224/480)).astype(np.int32)
                    t=chunk['t'].astype(np.float64)/1e6
                    value=torch.from_numpy(np.column_stack((x,y,t,np.where(chunk['p'],1,-1))))
                    ours=bn.features(chunk)
                    upstream=[fn(value,height=224,width=224).numpy() for fn in (bn._native.reshape_then_acc_count_pol,bn._native.reshape_then_acc_time_pol,bn._native.reshape_then_acc_adj_sort)]
                    err=[float(abs(h-u).max()) for h,u in zip(ours,upstream)]
                    assert np.max(err)<1e-6,(k,arm,err)
                    record['features'].append({'id':k,'arm':arm,'max_feature_error':err})
    for b in (11442,20000):
        rows=archives(b)
        valid=lambda arm,k:rows[arm][k][2]
        common={k for k in test if valid('continue',k) and valid('square',k)}
        diff={k for k in common if (rows['continue'][k][1]-rows['continue'][k][0])!=(rows['square'][k][1]-rows['square'][k][0])}
        changed={}
        for arm in ('continue','square'):
            changed[arm]={k for k in test if need(rows,'match',arm,k) is not None}
        assert not (changed['continue']&changed['square']) and changed['continue']|changed['square']==diff
        table=dict(n=36000,both_valid=len(common),different_counts=len(diff),not_both_complete=len(test-common),thinned={arm:len(changed[arm]) for arm in changed},under_30k={},equal_30k={})
        for arm in ('first','continue','square'):
            raw=[e-s for s,e,good in rows[arm].values() if good]
            table['under_30k'][arm]=sum(n<30000 for n in raw)
            table['equal_30k'][arm]=sum(n==30000 for n in raw)
        record['controls'][b]=table
    record['finished']=now()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    dump(OUTPUT/'input_verification.json',record)
    print(json.dumps(record['controls']),flush=True)
if __name__=='__main__': main()
