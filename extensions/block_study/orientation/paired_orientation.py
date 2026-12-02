"""Paired, complete-block spatial gradients from the same test photographs."""
from pathlib import Path
import csv, gzip, json,sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
BLUE, RUST, MUTED = "#115C73", "#8F482F", "#485457"
DATA=HERE.parent/"blocks/results";OUT=HERE/"results"
def rows(path):
    with gzip.open(path,"rt",newline="") as f: return list(csv.DictReader(f))
def describe(x):
    q=np.quantile(x,[0,.025,.25,.5,.75,.975,1.])
    return {"n":len(x),"mean":float(x.mean()),"quantiles":dict(zip(("min","q025","q25","median","q75","q975","max"),q))}

def main():
    manifest=list(csv.DictReader((PROJECT/"extensions/reference_adaptation/inputs/split_manifest.csv").open()))
    labels={r["source_id"]:int(r["label"]) for r in manifest if r["split"]=="test"}
    ids=np.array(sorted(labels)); cls=np.array([labels[k]-100 for k in ids])
    assert len(set(ids))==36000 and set(np.bincount(cls))=={40}
    budgets=sorted({30000,json.loads((DATA/"gate.json").read_text())["bmax"]}-{None})
    fig,axes=plt.subplots(len(budgets),2,squeeze=False,figsize=(160/25.4,len(budgets)*54/25.4),sharex=True,sharey=True)
    fig.subplots_adjust(left=.075,right=.985,top=.81,bottom=.24,wspace=.12,hspace=.52)
    output={}
    for i,b in enumerate(budgets):
        table={}
        for path in ("vertical","horizontal","square"):
            for r in rows(DATA/f"orientation_{path}.csv.gz"):
                if r["split"]!="test" or int(r["budget"])!=b:continue
                k=r["source_id"]; action=r["action"]
                tab=table.setdefault(action,{})
                assert k not in tab
                tab[k]=[float(r[t]) for t in ("n","span_us","active_pixels","ex","ey","oi")]
        oi,complete={},{}
        out={"block_size":b,"actions":{},"paired":{}}
        for action,records in table.items():
            assert records.keys()==labels.keys()
            n,t,active,ex,ey,raw=np.array([records[k] for k in ids]).T
            v=(n==b)&(ex+ey>0)&(t>0)
            g=np.divide(ey-ex,ey+ex,out=np.full(len(ex),np.nan),where=ex+ey>0)
            np.testing.assert_allclose(g,raw,equal_nan=True)
            oi[action]=g;complete[action]=v
            out["actions"][action]={"n_complete":int((n==b).sum()),"oi":describe(g[v]),
                                    "active_pixel_pct":describe(100*active[v]/(640*480)),
                                    "rate_events_per_ms":describe(n[v]*1000/t[v])}
        for j,a in enumerate(("vertical","horizontal")):
            use=complete[a]&complete["square"]
            diff=oi["square"][use]-oi[a][use]
            # Percentile interval for the paired population mean. No request ranking is involved.
            rng=np.random.default_rng(2026113002)
            sums=np.bincount(cls[use],weights=diff,minlength=900)
            nn=np.bincount(cls[use],minlength=900)
            bs=[]
            for k in range(2000):
                classes=rng.integers(900,size=900)
                bs.append(sums[classes].sum()/nn[classes].sum())
            rec=describe(diff)
            rec["mean_whole_class_95"]=np.percentile(bs,[2.5,97.5]).tolist()
            rec["positive_fraction"]=float(np.mean(diff>0))
            out["paired"][a]=rec
            ax=axes[i,j];edges=np.linspace(-2,2,101)
            heights,edges=np.histogram(diff,edges)
            assert heights.sum()==len(diff)
            ax.stairs(100*heights/len(diff),edges,fill=True,color=(BLUE,RUST)[j],linewidth=0)
            ax.axvline(0,color=MUTED,linewidth=.85,ls="--")
            ax.set_title("Square minus "+a,loc="left",fontsize=9,fontweight="bold",pad=6)
            if j==0:ax.set_ylabel("Photographs (%)")
            ax.set_xlabel("Paired orientation-index difference",labelpad=2)
            ax.spines[["right","top"]].set_visible(False); ax.yaxis.set_major_locator(MaxNLocator(4,integer=True))
            ax.tick_params(length=2.5)
            ax.text(.98,.93,f"N = {len(diff):,}",ha="right",va="top",transform=ax.transAxes,fontsize=8)
        output[b]=out
    # Show populated range, retain tail counts explicitly if the outer bins are empty.
    positive=[]
    for row in axes:
        for ax in row:
            path=ax.patches[0].get_data()
            x=path.edges[np.flatnonzero(path.values>0)[[0,-1]]]
            positive.extend([x[0]-.04,x[-1]+.08])
    limit=min(2,np.ceil(max(abs(np.array(positive)))*4)/4)
    axes[0,0].set_xlim(-limit,limit)
    axes[0,0].set_xticks(np.arange(-np.floor(limit/.5)*.5,limit+.001,.5))
    for ext in ("pdf","png"):fig.savefig(OUT/("Fig_paired_orientation."+ext),dpi=400)
    plt.close(fig)
    (OUT/"paired_orientation.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output,indent=2))

if __name__=="__main__":main()