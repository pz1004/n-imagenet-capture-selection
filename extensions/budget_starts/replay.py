"""Inference-free paired replay for rotating the starting trajectory."""
import argparse
import csv
import ctypes
import gzip
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
STATES=('histogram','convnext','eventclip')
MODELS=('R34-Hist','CNX-DiST','EventCLIP')
STARTS=('vertical','horizontal','square')
RULES=('replacement','averaging')
POPS=('all','complete_reranked','complete_original_requests')
DESIGNS=('within_class','whole_class')
FIELDS=('accuracy','minus_continuation','allocation_effect','expected_random_accuracy','expected_random_minus_continuation')

def read(p):
    opener=gzip.open if p.suffix=='.gz' else open
    with opener(p,'rt',newline='') as f:return list(csv.DictReader(f))

def library(folder):
    global LIB
    so=folder/'rank.so'
    subprocess.run(['c++','-O3','-std=c++17','-fPIC','-shared',str(HERE/'rank.cpp'),'-o',str(so)],check=True)
    LIB=ctypes.CDLL(str(so.resolve()))
    ptr=lambda dtype:np.ctypeslib.ndpointer(dtype=dtype,flags='C_CONTIGUOUS')
    LIB.bootstrap.argtypes=[ptr(np.uint16),ctypes.c_int,ctypes.c_int,ptr(np.int32),ptr(np.int8),ptr(np.int8),ptr(np.int8),ptr(np.float64)]

def kernel(weights,rank,common,first,gains):
    raw=np.empty((len(weights),3,15),np.float64)
    LIB.bootstrap(weights,len(weights),len(rank),rank,common,first,gains,raw)
    count=raw[:,:,0];quota=raw[:,:,1]
    scale=100/count[:,:,None]
    base=raw[:,:,2:3]
    directed=scale*(base+raw[:,:,9:15])
    uniform=scale*(base+raw[:,:,3:9]*(quota/count)[:,:,None])
    return raw[:,:,:3],directed.reshape(-1,3,2,3),uniform.reshape(-1,3,2,3)

def evaluate(inp,weights):
    values=[];info=[]
    for s,(rank,common,base,gains) in enumerate(inp):
        stats,directed,uniform=kernel(weights,rank,common,base,gains)
        delta=directed-directed[:,:,:,s:s+1]
        udiff=uniform-uniform[:,:,:,s:s+1]
        values.append(np.stack([directed,delta,delta-udiff,uniform,udiff],axis=-1))
        info.append(stats)
    return np.stack(values,axis=2),np.stack(info,axis=2)


def inputs(folder,state):
    rows=read(folder/f'decisions_{state}.csv.gz')
    ids=np.array([r['source_id'] for r in rows]); y=np.array([int(r['label']) for r in rows])
    assert len(set(ids))==36000
    np.testing.assert_array_equal(y,np.repeat(np.arange(100,1000),40))
    common=np.array([int(r['all_six_complete']) for r in rows],np.int8)
    data=[]
    for start in STARTS:
        score=np.array([float(r[start+'_msp']) for r in rows])
        rank=(np.argsort(score,kind='stable') if start=='vertical' and state!='eventclip' else np.lexsort((ids,score))).astype(np.int32)
        mask=np.zeros(len(ids),bool);mask[rank[:10800]]=True
        np.testing.assert_array_equal(mask,[int(r[start+'_requested']) for r in rows])
        first=np.array([int(r[start+'_first_class']) for r in rows])
        base=(first==y).astype(np.int8)
        gains=[]
        for rule in RULES:
            for follow in STARTS:
                pred=np.array([int(r[start+'_'+follow+'_'+rule]) for r in rows])
                ok=np.array([int(r[start+'_'+follow+'_complete']) for r in rows],bool)
                np.testing.assert_array_equal(pred[~ok],first[~ok])
                gains.append((pred==y).astype(np.int8)-base)
        data.append((rank,common,base,np.stack(gains,axis=1).copy()))
    return data

def run(state):
    inp=inputs(args.results,state)
    point,summary=evaluate(inp,np.ones((1,36000),np.uint16))
    np.save(OUT/f'point_{state}.npy',point[0])
    for d,design in enumerate(DESIGNS) if args.bootstrap else []:
        rng=np.random.default_rng(2026113001+d)
        series=[]
        for offset in range(0,2000,25):
            weights=[]
            for rep in range(25):
                if design=='whole_class':
                    w=np.repeat(np.bincount(rng.integers(900,size=900),minlength=900),40)
                else:
                    ix=(40*np.arange(900)[:,None]+rng.integers(40,size=(900,40))).ravel()
                    w=np.bincount(ix,minlength=36000)
                weights.append(w)
            values,_=evaluate(inp,np.asarray(weights,np.uint16));series.append(values)
        np.save(OUT/f'{design}_{state}.npy',np.concatenate(series,axis=0))
    print('computed',state,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=HERE/'results')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',choices=STATES,action='append')
    p.add_argument('--bootstrap',action='store_true',help='Regenerate both paired sets of 2,000 draws')
    args=p.parse_args()
    OUT=args.output;OUT.mkdir(parents=True,exist_ok=True);library(OUT)
    for state in (args.model or STATES):
        run(state)
        for prefix in ('point',*(DESIGNS if args.bootstrap else ())):
            expected=args.results/f'{prefix}_{state}.npy'
            if expected.exists():
                np.testing.assert_allclose(np.load(OUT/expected.name),np.load(expected),atol=1e-12,rtol=0)
