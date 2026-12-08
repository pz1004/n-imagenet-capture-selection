"""Render the first frozen-hash R34-Hist request in each replacement-outcome class."""
import argparse, csv, gzip, hashlib, io, json, sys, textwrap, zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=HERE/"results"
MUTED="#495564"
REF=ROOT/"extensions/reference_adaptation"
ACTIONS=("first","continue","horizontal","square")
TITLES=("First vertical","Next vertical","Horizontal","6-mm square")
CASES=("Square alone corrects","Continuation alone corrects","Square overturns","Continuation overturns")

def read(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt",newline="") as f:
        return {r["source_id"]:r for r in csv.DictReader(f)}

def classes(name_file):
    rows=list(csv.DictReader((ROOT/"data/class_map.csv").open()))
    lines=name_file.read_text().splitlines()
    names=dict(line.split(maxsplit=1) for line in lines)
    assert len(rows)==len(names)==1000 and all(r["synset"] in names for r in rows)
    return {int(r["label"]):names[r["synset"]] for r in rows}

def order(k):return hashlib.sha256(("split/"+k).encode()).digest()[:8],k

def main(args):
    data=[read(REF/"predictions/histogram/test"/action/"predictions.csv.gz") for action in ACTIONS]
    ids=set((REF/"masks/test/s0.txt").read_text().splitlines())
    assert len(ids)==10800 and all(ids<=set(d) for d in data)
    def is_correct(d,k):
        row=d[k]
        p=int(row["s0_class"] if int(row["evaluated"]) else data[0][k]["s0_class"])
        return p==int(row["label"])
    def cases(k):
        f,c,_,s=[is_correct(d,k) for d in data]
        return (not f and s and not c,not f and c and not s,f and not s,f and not c)
    eligible=[[k for k in sorted(ids,key=order) if cases(k)[i]] for i in range(4)]
    chosen=[a[0] for a in eligible]
    published=json.loads((OUT/"examples.json").read_text())
    assert [r["source_id"] for r in published]==chosen
    assert [r["eligible"] for r in published]==[len(x) for x in eligible]
    for rec,k in zip(published,chosen):
        assert rec["truth"]==int(data[0][k]["label"])
        for block,table in zip(rec["blocks"],data):
            row=table[k]
            assert (block["effective"],block["start"],block["stop"])==(
                int(row["s0_class"] if int(row["evaluated"]) else data[0][k]["s0_class"]), int(row["start"]),int(row["stop"]))
    print("Verified selection and observed decisions for all four cases.")
    if args.archives is None: return
    if args.class_names is None: raise ValueError("--class-names is required to render examples")
    names=classes(args.class_names)
    records=[]; frames=[]
    for i,k in enumerate(chosen):
        r={"case":CASES[i],"eligible":len(eligible[i]),"source_id":k,"hash_prefix":order(k)[0].hex(),"truth":int(data[0][k]["label"]),"blocks":[]}
        r["truth_name"]=names[r["truth"]]; images=[]
        for j,mode in enumerate((6,6,7,3)):
            stem=f"extracted_val_mode_{mode}"
            with zipfile.ZipFile(args.archives/(stem+".zip")) as z: blob=z.read(f"{stem}/{k}.npz")
            row=data[j][k]; start,stop=int(row["start"]),int(row["stop"])
            with np.load(io.BytesIO(blob),allow_pickle=False) as z: events=z["event_data"].reshape(-1)
            e=events[start:stop]
            assert len(events)==int(row["raw_events"])
            if len(e): assert [int(e["t"][0]),int(e["t"][-1])]==[int(row["first_us"]),int(row["last_us"])]
            pix=(e["x"].astype(int)//2)+(e["y"].astype(int)//2)*320
            pos=e["p"]>0
            a=np.bincount(pix[pos],minlength=320*240)-np.bincount(pix[~pos],minlength=320*240)
            assert a.sum()==2*pos.sum()-len(pos)
            pred=int(row["s0_class"]); ok=int(row["evaluated"])
            effective=pred if ok else int(data[0][k]["s0_class"])
            r["blocks"].append(dict(action=ACTIONS[j],start=start,stop=stop,n=len(e),evaluated=ok,pred=pred,effective=effective,pred_name=names[effective],member_sha256=hashlib.sha256(blob).hexdigest()))
            images.append(a.reshape(240,320))
        records.append(r);frames.append(images)
    assert records==published
    "Use one row for an image selected by more than one case."
    groups={}
    for i,rec in enumerate(records): groups.setdefault(rec['source_id'],[]).append(i)
    fig=plt.figure(figsize=(160/25.4,117/25.4))
    # A row starts with ground truth, and each classifier prediction stays with its image.
    for j,title in enumerate(TITLES):
        fig.text(.255+.209*j,.989,title,fontsize=8.5,fontweight="bold",ha="center",va="top")
    for row,group in enumerate(groups.values()):
        i=group[0]; rec=records[i]
        title=CASES[i] if len(group)==1 else 'Both overturn'
        top=.936-row*.304
        fig.text(.012,top-.037,"\n".join(textwrap.wrap(title,width=14)),ha="left",va="top",fontsize=8.3,fontweight="bold")
        fig.text(.012,top-.152,"True class\n"+"\n".join(textwrap.wrap(rec["truth_name"],14)),ha="left",va="top",fontsize=8.0,color=MUTED)
        for j,block in enumerate(rec["blocks"]):
            x=.160+.209*j; width=.192
            ax=fig.add_axes([x,top-.190,width,.190])
            a=frames[i][j]
            im=ax.imshow(a,cmap="gray",vmin=-3,vmax=3,interpolation="nearest",aspect="equal")
            np.testing.assert_array_equal(im.get_array(),a)
            ax.set(xticks=[],yticks=[])
            for edge in ax.spines.values(): edge.set_color(MUTED);edge.set_linewidth(.45)
            title=block["pred_name"] if block["evaluated"] else block["pred_name"]+" (first kept)"
            fig.text(x+width/2,top-.205,"\n".join(textwrap.wrap(title,21)),ha="center",va="top",fontsize=8.1,
                     fontweight="bold" if block["effective"]==rec["truth"] else "normal")
    fig.text(.012,.004,"Signed event count in 2 × 2 pixels: black ≤ −3, gray 0, white ≥ +3.",color=MUTED,fontsize=8,va="bottom")
    for ext in ("pdf","png"): fig.savefig(OUT/("Fig_request_examples."+ext),dpi=400)
    plt.close(fig)
    print(json.dumps([{k:r[k] for k in ("case","source_id","truth_name","eligible")} for r in records],indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives",type=Path,help="Directory containing validation recording ZIPs for modes 3, 6 and 7")
    parser.add_argument("--class-names",type=Path,help="EventCLIP datasets/files/CLIP-IN_ClassNames.txt")
    main(parser.parse_args())
