"""Reproduce held-out logits using only published moments, released weights, and event archives."""
from pathlib import Path
import csv,json,hashlib
from zipfile import ZipFile
import torch,numpy as np
import batchnorm as bn
from config import csvrows,rawfile,recordings,extract,window,dump,sha

@torch.inference_mode()
def run():
    records=[]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    for cond in ('vertical','square'):
        d=bn.OUTPUT/'bn'/cond
        fit=json.loads((d/'fit.json').read_text())
        order=hashlib.sha256(('\n'.join(bn.adaptation_ids())+'\n').encode()).hexdigest()
        assert fit['source_order_sha256']==order and fit['n']==4500 and fit['n_batches']==225
        with ZipFile(rawfile(cond)) as z:
            raw=bn.networks();adapted=bn.networks()
            for name,net in zip(bn.NAMES,adapted):
                p=d/f'{name}.pt';assert sha(p)==fit['sha256'][p.name]
                moments=torch.load(p,weights_only=True,map_location='cuda')
                for key,buf in net.named_buffers():buf.copy_(moments[key])
            truth,mapping=recordings(z)
            for arm in (('first','continue') if cond=='vertical' else ('square',)):
                folder=d/arm
                rows=csvrows(folder/'sources.csv')
                assert len(rows)==len(set(r['source_id'] for r in rows))==36000
                for start in (0,18000):
                    chunk=rows[start:start+bn.BATCH];features=[]
                    for row in chunk:
                        k=row['source_id'];ev=extract(z.read(mapping[k]));a,b,ok=window(ev,'time',20000,arm=='continue')
                        assert truth[k]==int(row['label']) and b-a==int(row['events'])
                        valid=bool(int(row['valid']))
                        assert valid==(ok or arm=='first')
                        features.append(bn.features(ev[a:b]) if valid else None)
                    take=[i for i,fr in enumerate(features) if fr is not None]
                    for j,name in enumerate(bn.NAMES):
                        inputs=torch.from_numpy(np.stack([features[i][j] for i in take])).cuda()
                        for state,net in [('bn',adapted[j]),('released',raw[j])]:
                            if name=='histogram' and state=='released':continue
                            expected=np.load(folder/f'{state}_{name}.npy',mmap_mode='r')[np.asarray(take)+start]
                            actual=net(inputs).float().cpu().numpy()
                            np.testing.assert_allclose(actual,expected,atol=3e-5,rtol=2e-5)
                            np.testing.assert_array_equal(actual.argmax(1),expected.argmax(1))
                            records.append(dict(condition=cond,arm=arm,state=state,model=name,start=start,n=len(take),
                                                max_abs=float(np.abs(actual-expected).max())))
    assert len(records)==30
    dump(bn.OUTPUT/'moment_score_verification.json',dict(checks=records))

if __name__=='__main__':run()
