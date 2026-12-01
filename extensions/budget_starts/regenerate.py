"""Regenerate the horizontal or square continuation or short first-block supplement."""
import argparse
import csv
import gzip
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

HERE=Path(__file__).resolve().parent

@torch.inference_mode()
def run(args):
    root=args.repo_root.resolve()
    sys.path.insert(0,str(root))
    from extensions.reference_continuation import regenerate as hist
    from extensions.convnext import regenerate as conv
    from extensions.dist import regenerate as dist
    from extensions.strong_reference import regenerate as clip
    from regeneration.infer import verify_file, csv_rows, classifier, recording_key
    archives={(r['kind'],r['condition_or_model']):r for r in csv_rows(root/'data/input_releases.csv') if r['model_set']=='full'}
    verify_file(args.archive,archives['event_archive',{'square':'variant5','horizontal':'horizontal'}[args.start]])
    table=dist.source_info()
    labels=clip.read_labels(root/'data/class_map.csv')
    meta_path=root/'extensions/reference_adaptation/predictions/convnext/test'/args.start/'predictions.csv'
    with meta_path.open(newline='') as f:
        lengths={r['source_id']:int(r['raw_events']) for r in csv.DictReader(f)}
    assert len(lengths)==36000
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    if args.model=='histogram':
        net=classifier(args.weights,'histogram',archives['checkpoint','histogram'],1000,'cuda')
    elif args.model=='convnext':
        pin=json.loads((root/'extensions/convnext/provenance.json').read_text())['checkpoint']
        dist.check_file(args.weights,pin['sha256'])
        net=conv.load_model(args.weights,pin).to(device='cuda',memory_format=torch.channels_last)
    else:
        if not all((args.openai_clip,args.eventclip,args.nerv,args.clip_weights)):
            raise ValueError('EventCLIP requires its three upstream code directories and base CLIP weights.')
        eventclip=clip.load_model(args,labels)
    assert not args.output.exists(),'Choose a new output directory.'
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=args.output.parent) as temp, args.archive.open('rb',buffering=8*2**20) as stream, ZipFile(stream) as archive:
        temp=Path(temp);stage=temp/'output';stage.mkdir()
        encoder=dist.build_encoder(temp,root/'extensions/convnext/encode.cpp') if args.model=='convnext' else None
        entries=[(recording_key(e.filename),e) for e in archive.infolist() if e.filename.endswith('.npz')]
        assert len(entries)==50000 and {k for k,_ in entries}==set(table)
        group=[(k,e) for k,e in entries if k in lengths]
        if args.source_id:
            ix=next(i for i,(k,_) in enumerate(group) if k==args.source_id)
            group=group[ix//32*32:ix//32*32+32]
        def included(k):
            return args.part=='continue' or lengths[k]<30000
        expected=sum(included(k) and (not args.source_id or k==args.source_id) for k,e in group)
        if not expected:
            raise ValueError('No qualifying photographs. A short first block contains fewer than 30,000 events.')
        arr=np.lib.format.open_memmap(stage/'logits.npy','w+',np.float32,(expected,1000))
        index=0
        with (stage/'predictions.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(clip.FIELDS)
            for lo in range(0,len(group),32):
                selected=[(k,e) for k,e in group[lo:lo+32] if included(k)]
                if not selected:continue
                items=[(k,table[k][0],archive.read(e)) for k,e in selected]
                kind='first' if args.part=='short-prefix' else 'continue'
                if args.model=='eventclip':
                    result,values=clip.predict_batch([(k,y,io.BytesIO(b)) for k,y,b in items],kind,*eventclip)
                else:
                    result=[];images=[]
                    for k,y,blob in items:
                        if args.model=='histogram':
                            timing,image=hist.prepare(blob,k,kind)
                        else:
                            imgs,timing=dist.encode(blob,k,['first' if kind=='first' else 'second'],encoder)
                            timing=(*timing,int(kind=='first' or timing[2]-timing[1]==30000))
                            image=imgs[0] if timing[-1] else None
                        if image is not None:images.append(image)
                        result.append([k,y,*timing,-1,''])
                    ok=[i for i,r in enumerate(result) if r[7]]
                    values=np.full((len(result),1000),np.nan,np.float32)
                    if ok:
                        x=torch.from_numpy(np.stack(images)).cuda()
                        if args.model=='convnext':x=x.contiguous(memory_format=torch.channels_last)
                        v=net(x).float().cpu().numpy()
                        values[ok]=v
                        confidence=1/np.exp(v.astype(float)-v.max(1,keepdims=True)).sum(1)
                        for i,p,c in zip(ok,v.argmax(1),confidence):result[i][-2:]=[int(p),float(c)]
                for row,vector in zip(result,values):
                    if args.source_id and row[0]!=args.source_id:continue
                    assert int(row[2])==lengths[row[0]]
                    w.writerow(row);arr[index]=vector;index+=1
        arr.flush();del arr
        assert index==expected
        stage.rename(args.output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=('histogram','convnext','eventclip'))
    p.add_argument('start',choices=('horizontal','square'))
    p.add_argument('part',choices=('continue','short-prefix'))
    p.add_argument('--repo-root',type=Path,default=HERE.parents[1])
    for name in ('weights','archive','output'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('openai-clip','nerv','eventclip','clip-weights'):p.add_argument('--'+name,type=Path)
    p.add_argument('--source-id')
    run(p.parse_args())
