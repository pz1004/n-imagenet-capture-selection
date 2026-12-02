"""Paths, manifest and chronological windows for the alternate block study."""
from pathlib import Path
import csv, gzip, hashlib, io, json, os, sys
from zipfile import ZipFile
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RESULT=HERE/'results'
RESULT.mkdir(exist_ok=True)
SCRATCH=Path(os.environ.get('BLOCK_STUDY_SCRATCH',ROOT/'runs/block-study-logits'))
RAW=Path(os.environ.get('NIMAGENET_ARCHIVE_DIR',ROOT/'archives'))
CHECK=ROOT/'data'
SPLIT=ROOT/'extensions/reference_adaptation/inputs/split_manifest.csv'
with (CHECK/'input_releases.csv').open(newline='') as f:
    INPUTS={r['condition_or_model']:dict(filename=r['file'],size_bytes=int(r['size_bytes']),sha256=r['sha256'])
            for r in csv.DictReader(f) if r['model_set']=='full' and r['kind']=='event_archive'}
sq=json.loads((ROOT/'extensions/variant5/input_checks.json').read_text())['archive']
INPUTS['square']=dict(filename=sq['filename'],size_bytes=sq['bytes'],sha256=sq['sha256'])
MODELS=('histogram','convnext','eventclip')
DIRS=[ROOT/'extensions'/p for p in ('reference_continuation','convnext_continuation','strong_reference')]
CANDIDATES=(30000,60000,90000,120000)

def csvrows(path):
    op=gzip.open if str(path).endswith('.gz') else open
    with op(path,'rt',newline='') as f: return list(csv.DictReader(f))

def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def dump(path,obj):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def recordings(z):
    m=csvrows(SPLIT)
    truth={r['source_id']:int(r['label']) for r in m if r['split']=='test'}
    assert len(truth)==36000
    entries={Path(i.filename).parent.name+'/'+Path(i.filename).stem:i for i in z.infolist() if i.filename.endswith('.npz')}
    assert len(entries)==50000 and truth.keys()<=entries.keys()
    return truth,entries

def rawfile(cond):
    p=RAW/INPUTS[cond]['filename']
    assert p.stat().st_size==INPUTS[cond]['size_bytes']
    return p

def extract(blob):
    with np.load(io.BytesIO(blob),allow_pickle=False) as f: return f['event_data'].reshape(-1)

def usable_ticks(ev):
    t=ev['t']; drops=np.flatnonzero(t[1:]<t[:-1]); return t[:drops[0]+1] if len(drops) else t

def window(ev,kind,budget,second):
    n=len(ev)
    if kind=='events':
        lo=min(budget,n) if second else 0
        hi=min(lo+budget,n)
        complete=(hi-lo==budget)
    else:
        t=usable_ticks(ev)
        start=int(t[0])
        lo=int(np.searchsorted(t,start+budget,'left')) if second else 0
        hi=int(np.searchsorted(t,start+budget*(1+second),'left'))
        complete=int(t[-1])>=start+budget*(1+second) and hi>lo
    return lo,hi,complete

def original_tables():
    return {c:{r['source_id']:r for r in csvrows(DIRS[2]/'outputs'/f/'predictions.csv')}
            for c,f in [('vertical','first'),('square','square'),('horizontal','horizontal')]}

def gate():
    tab=original_tables()['vertical']
    rows=list(tab.values())
    assert len(tab)==36000 and all(int(r['start'])==0 for r in rows)
    masks=ROOT/'extensions/reference_adaptation/masks/test'
    has={name:set(p.read_text().splitlines()) for name,p in zip(MODELS,(masks/'s0.txt',masks/'convnext.txt',DIRS[2]/'requested_ids.txt'))}
    assert all(len(v)==10800 and v<=tab.keys() for v in has.values())
    span=[int(r['last_us'])-int(r['first_us']) for r in rows]
    med=float(np.median(span))
    completion={str(b):{name:sum(int(tab[k]['raw_events'])>=2*b for k in ks) for name,ks in has.items()} for b in CANDIDATES}
    eligible=[int(b) for b,c in completion.items() if min(c.values())>=.95*10800]
    out=dict(reference_requests=10800,completions=completion,bmax=max(eligible,default=None),time30_us=int(np.floor(med+.5)),median_span_raw_us=med)
    dump(RESULT/'gate.json',out)
    print(json.dumps(out),flush=True)

if __name__=='__main__': gate()
