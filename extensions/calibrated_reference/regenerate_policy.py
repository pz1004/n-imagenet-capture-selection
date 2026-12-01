"""Score the frozen policy-calibration half of N-ImageNet with fine-tuned EventCLIP."""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch

BASE=Path(__file__).resolve().parent.parent / 'strong_reference'
sys.path.insert(0,str(BASE))
from regenerate import FIELDS,digest,load_model,predict_batch,read_labels,source_key

@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    ids=read_labels(args.class_map)
    ix={s:i for i,s in enumerate(ids)}
    registry=json.loads((BASE/'inputs.json').read_text())
    assert digest(args.archive)==registry['stage_archives'][args.stage]['sha256']
    with args.manifest.open(newline='') as f:
        rows=sorted((r for r in csv.DictReader(f) if r['split']=='calibration'),
                    key=lambda r:(int(r['label']),hashlib.sha256(('split/'+r['source_id']).encode()).digest()[:8],r['source_id']))
    assert len(rows)==9000 and all(ix[r['source_id'].split('/')[0]]==int(r['label']) for r in rows)
    wanted={r['source_id'] for j,r in enumerate(rows) if j%10>=5}
    model=load_model(args,ids)
    args.output.mkdir(parents=True,exist_ok=True)
    with args.archive.open('rb',buffering=8<<20) as raw,ZipFile(raw) as z:
        all_members=[(source_key(m.filename),m) for m in z.infolist() if m.filename.endswith('.npz')]
        assert len({k for k,m in all_members})==len(all_members)==50000
        use=[(k,m) for k,m in all_members if k in wanted]
        assert len(use)==4500
        values=np.lib.format.open_memmap(args.output/'logits.npy','w+',np.float32,(4500,1000))
        with (args.output/'predictions.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(FIELDS)
            for j in range(0,len(use),32):
                group=[(k,ix[k.split('/')[0]],io.BytesIO(z.read(m))) for k,m in use[j:j+32]]
                labels,logits=predict_batch(group,args.stage,*model)
                writer.writerows(labels);values[j:j+len(group)]=logits
        values.flush()
    report={'split':'policy','stage':args.stage,'count':4500,'files':{f:digest(args.output/f) for f in ('predictions.csv','logits.npy')}}
    (args.output/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('eventclip','openai-clip','nerv','weights','clip-weights','class-map','output','manifest','archive'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--stage',required=True,choices=('first','continue','horizontal','square'))
    run(p.parse_args())
