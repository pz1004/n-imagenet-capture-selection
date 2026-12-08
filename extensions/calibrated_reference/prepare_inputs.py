"""Restore the frozen 30% reference inputs from the public data releases."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parent.parent
ACTIONS=('first','continue','horizontal','square')

def extract(z,key,file):
    file.parent.mkdir(parents=True,exist_ok=True)
    with z.open(key) as src,file.open('wb') as dst:
        shutil.copyfileobj(src,dst)

def main(args):
    dest=HERE/'inputs'
    dest.mkdir(exist_ok=True)
    base='extensions/reference_adaptation'
    manifest=REPO/base/'inputs/split_manifest.csv'
    with manifest.open(newline='') as fp:
        records=list(csv.DictReader(fp))
    with (REPO/'data/class_map.csv').open(newline='') as fp:
        lookup={r['synset']:int(r['label']) for r in csv.DictReader(fp)}
    assert len(records)==len({r['source_id'] for r in records})==45000
    assert all(lookup[r['source_id'].split('/')[0]]==int(r['label']) for r in records)
    for split in ('policy','test'):
        group=sorted((r for r in records if r['split']==('test' if split=='test' else 'calibration')),
                     key=lambda r:(int(r['label']), hashlib.sha256(('split/'+r['source_id']).encode()).digest()[:8],r['source_id']))
        if split=='policy':
            group=[r for j,r in enumerate(group) if j%10>=5]
        labels=np.array([int(r['label']) for r in group])
        np.testing.assert_array_equal(labels,np.repeat(np.arange(100,1000),40 if split=='test' else 5))
        np.savez_compressed(dest/f'{split}_sources.npz',source_id=np.array([r['source_id'] for r in group]),label=labels)
    with ZipFile(args.eventclip_reference) as event_test,ZipFile(args.eventclip_policy) as event_policy:
        for a in ACTIONS:
            with ZipFile(args.cnn_assets / f'reference-{a}-logits-v1.8.0.zip') as archive:
                for split in ('test','policy'):
                    for model,family in (('R34-Hist','histogram'),('CNX-DiST','convnext'),('EventCLIP','eventclip')):
                        out=dest/model/split/a
                        out.mkdir(parents=True,exist_ok=True)
                        if model=='EventCLIP':
                            folder=Path('extensions/strong_reference/outputs' if split=='test' else 'extensions/calibrated_reference/eventclip_policy')/a
                            z=event_test if split=='test' else event_policy
                        else:
                            folder=Path(base)/'predictions'/family/split/a
                            z=archive
                        meta=REPO/folder
                        receipt=json.loads((meta/'receipt.json').read_text())
                        name='logits.npy' if 'logits.npy' in receipt['files'] else 'logits_s0.npy'
                        csv_name=next(k for k in receipt['files'] if k.endswith(('.csv','.csv.gz')))
                        for f in ('receipt.json',csv_name):
                            shutil.copyfile(meta/f,out/f)
                        extract(z,(folder/name).as_posix(),out/name)
                        for f in (csv_name,name):
                            with (out/f).open('rb') as fp:
                                assert hashlib.file_digest(fp,'sha256').hexdigest()==receipt['files'][f],(folder,f)
    print('Verified and aligned split metadata and all 24 reference input blocks.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('cnn-assets','eventclip-reference','eventclip-policy'):
        p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
