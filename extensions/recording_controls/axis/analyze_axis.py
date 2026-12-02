"""Paired whole-class replay of chronological changes to a same-axis or alternate recording."""
import csv
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("NIMAGENET_REPO_ROOT", HERE.parents[2])).resolve()
sys.path.insert(0,str(ROOT/'extensions/block_study/blocks'))
import summarize as block
STARTS=ROOT/'extensions/budget_starts'
sys.path.insert(0,str(STARTS))
from verify_logits import read_block
SCRATCH = Path(os.environ.get("RECORDING_CONTROL_SCRATCH",ROOT/"runs/recording-controls"))/"axis"
RESULT = Path(os.environ.get('RECORDING_CONTROL_AXIS_RESULTS', HERE/'results'))
RESULT.mkdir(exist_ok=True,parents=True)
WINDOWS = ('events30000','time11442','time20000')
COLS=('preferred_minus_same_axis','same_axis_minus_stop','preferred_minus_stop',
      'same_axis_minus_continuation','preferred_minus_continuation')
MODELS=block.MODELS
RULES=block.RULES
IDS=block.ids; Y=block.y; N=len(Y); K=10800


def write_csv(path,rows):
    with path.open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def new_probs(path,model,check=True):
    if check:
        receipt=json.loads((path/'receipt.json').read_text())
        for name in ('sources.csv',model+'.npy','native_multiview.npz'):
            assert block.sha(path/name) == receipt['sha256'][name]
    return block.probs(path,model)


def start_prob(start,window,model):
    if window=='events30000':
        reference = ROOT/'extensions/strong_reference/outputs' if model=='eventclip' else ROOT/'extensions/reference_adaptation/predictions'/model/'test'
        reference = Path(os.environ.get({'histogram':'HISTOGRAM_REFERENCE','convnext':'CONVNEXT_REFERENCE','eventclip':'EVENTCLIP_REFERENCE'}[model],reference))
        arm='first' if start=='vertical' else 'horizontal'
        short=Path(os.environ.get('STARTING_TRAJECTORY_LOGITS',STARTS/'outputs'))/start/'short_prefix'/model if start=='horizontal' else None
        pred,msp,prob,complete=read_block(reference/arm,IDS,Y,short=short)
        return prob,complete,msp
    if start=='vertical':
        prob,meta=new_probs(block.SCRATCH/window/'vertical'/'first',model,False)
    else:
        prob,meta=new_probs(SCRATCH/start/window,model)
    assert meta['evaluated'].all()
    return prob,meta['complete'].astype(bool),prob.max(axis=1)


def outcomes(first,follow,complete):
    base=first.argmax(1)
    replace=np.where(complete,follow.argmax(1),base)
    avg=np.empty(N,int)
    for lo in range(0,N,360):
        sl=slice(lo,lo+360)
        avg[sl]=np.where(complete[sl],(first[sl]+follow[sl]).argmax(1),base[sl])
    return np.array([replace,avg]).T


def historical(start,window,model,first):
    """Fixed candidate and continuation predictions for the two release formats."""
    if window=='events30000':
        fname=STARTS/'results'/f'decisions_{model}.csv.gz'
        rr,_=block.ordered(block.csvrows(fname))
        arm='square' if start=='vertical' else 'vertical'
        hal=[np.array([[int(r[start+'_'+a+'_'+rule]) for rule in RULES] for r in rr]) for a in (arm,start)]
        cov=[np.array([int(r[start+'_'+a+'_complete']) for r in rr],bool) for a in (arm,start)]
        return hal[0],cov[0],hal[1],cov[1]
    if start=='vertical':
        fname=block.RESULT/f'decisions_{window}_{model}.csv.gz'
        rr,_=block.ordered(block.csvrows(fname))
        hal=[np.array([[int(r[a+'_'+rule]) for rule in RULES] for r in rr]) for a in ('square','continue')]
        cov=[np.array([int(r[a+'_complete']) for r in rr],bool) for a in ('square','continue')]
        return hal[0],cov[0],hal[1],cov[1]
    v,vm=new_probs(block.SCRATCH/window/'vertical'/'first',model,False)
    vc=vm['complete'].astype(bool)
    candidate=outcomes(first,v,vc);del v
    path=SCRATCH/'horizontal_continue'/window
    if (path/'receipt.json').exists():
        h,hm=new_probs(path,model)
        hc=hm['complete'].astype(bool)
        return candidate,vc,outcomes(first,h,hc),hc
    return candidate,vc,None,None


def evaluate(start,window,model):
    startp,first_complete,msp=start_prob(start,window,model)
    assert startp.shape==(N,1000) and np.isfinite(startp).all()
    target='variant1' if start=='vertical' else 'variant2'
    cmp_prob,cmp_meta=new_probs(SCRATCH/target/window,model)
    same_complete=cmp_meta['complete'].astype(bool)
    np.testing.assert_array_equal(cmp_meta['evaluated'].astype(bool),same_complete)
    same=outcomes(startp,cmp_prob,same_complete);del cmp_prob
    preferred,preferred_complete,cont,cont_complete=historical(start,window,model,startp)
    first=startp.argmax(1);del startp
    base=(first==Y).astype(int)
    rank=np.lexsort((IDS,msp))
    request=np.zeros(N,bool);request[rank[:K]]=True
    if start=='vertical' and window=='events30000':
        masks=ROOT/'extensions/reference_adaptation/masks/test'
        source={'histogram':masks/'s0.txt','convnext':masks/'convnext.txt','eventclip':ROOT/'extensions/strong_reference/requested_ids.txt'}[model]
        expected=set(source.read_text().splitlines())
        assert set(IDS[request])==expected
    if window=='events30000' or start=='vertical':
        fname=STARTS/'results'/f'decisions_{model}.csv.gz' if window=='events30000' else block.RESULT/f'decisions_{window}_{model}.csv.gz'
        rr,_=block.ordered(block.csvrows(fname))
        old_req=start+'_requested' if window=='events30000' else 'requested'
        old_first=start+'_first_class' if window=='events30000' else 'first'
        np.testing.assert_array_equal(first,[int(r[old_first]) for r in rr])
        np.testing.assert_array_equal(request,[int(r[old_req]) for r in rr])
    prec=(preferred==Y[:,None]).astype(int);compar=(same==Y[:,None]).astype(int)
    vals=[prec-compar,compar-base[:,None],prec-base[:,None]]
    if cont is not None:
        c=(cont==Y[:,None]).astype(int);vals.extend([compar-c,prec-c])
    data=np.column_stack(vals)
    point=np.r_[data[request].sum(0)*100/N, data.sum(0)*30/N]
    boot=block.resample(rank,data)
    # Algebraic identity against independently materialized full-cohort action decisions.
    for j in range(2):
        pol1=np.where(request,preferred[:,j],first);pol2=np.where(request,same[:,j],first)
        np.testing.assert_allclose(point[j],100*((pol1==Y).mean()-(pol2==Y).mean()),atol=1e-12)
        np.testing.assert_allclose(boot[:,j],boot[:,4+j]-boot[:,2+j],atol=1e-12)
    limits=np.percentile(boot,[2.5,97.5],axis=0)
    rows=[]
    for allocation,jj in [('directed',0),('expected_random',1)]:
        for idx,name in enumerate(COLS[:len(vals)]):
            for j,rule in enumerate(RULES):
                ix=jj*data.shape[1]+2*idx+j
                rows.append(dict(start=start,window=window,model=model,allocation=allocation,rule=rule,contrast=name,
                                 estimate=point[ix],lo=limits[0,ix],hi=limits[1,ix],first_accuracy=100*base.mean(),
                                 complete_same_axis=int(same_complete.sum()),complete_requested_same_axis=int(same_complete[request].sum()),
                                 complete_primary=int(preferred_complete.sum()),complete_requested_primary=int(preferred_complete[request].sum()),
                                 complete_cont=int(cont_complete.sum()) if cont_complete is not None else '',
                                 complete_requested_cont=int(cont_complete[request].sum()) if cont_complete is not None else ''))
    out=RESULT/f'{start}_{window}_{model}'
    np.savez_compressed(out.with_suffix('.npz'),source_id=IDS,label=Y,first=first,first_msp=msp,request=request,
                        alternative=preferred,same_axis=same,continuation=cont if cont is not None else np.array([],dtype=int),
                        first_complete=first_complete,same_axis_complete=same_complete,preferred_complete=preferred_complete,
                        continuation_complete=cont_complete if cont_complete is not None else np.array([],dtype=bool),
                        boot_draws=boot)
    write_csv(out.with_suffix('.csv'),rows)
    print(start,window,model,[r['estimate'] for r in rows if r['contrast']==COLS[0]],flush=True)


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--with-timed-h-cont',action='store_true',help='require and regenerate rows for requested horizontal continuation')
    args=p.parse_args()
    for start in ('vertical','horizontal'):
        for window in ('time20000','events30000','time11442'):
            alt=SCRATCH/('variant1' if start=='vertical' else 'variant2')/window
            if not (alt/'receipt.json').exists():continue
            if start=='horizontal' and window!='events30000' and not (SCRATCH/'horizontal'/window/'receipt.json').exists(): continue
            for m in MODELS:
                dest=RESULT/f'{start}_{window}_{m}.csv'
                need=args.with_timed_h_cont and start=='horizontal' and window!='events30000'
                if dest.exists():
                    if not need: continue
                    if block.csvrows(dest)[0]['complete_cont']:continue
                if need: assert (SCRATCH/'horizontal_continue'/window/'receipt.json').is_file()
                evaluate(start,window,m)
    rows=[row for p in sorted(list(RESULT.glob('vertical_*.csv'))+list(RESULT.glob('horizontal_*.csv'))) for row in block.csvrows(p)]
    if args.with_timed_h_cont and len(rows)!=360:
        raise ValueError(f"Expected 360 estimates across the complete score set, found {len(rows)}. Check each extraction directory and the continuation scores.")
    if rows:
        write_csv(RESULT/'all_contrasts.csv',rows)
        write_csv(RESULT/'primary_contrasts.csv',[r for r in rows if r['contrast']==COLS[0]])

if __name__=='__main__':main()
