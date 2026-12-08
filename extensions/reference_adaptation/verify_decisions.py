"""Audit every per-source policy row, request list and run-to-run summary from block predictions."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

import analyze_paired as a

HERE=Path(__file__).resolve().parent


def check(model, split):
    manifest=HERE/"inputs/split_manifest.csv"
    ids,labels=a.ordered_ids(manifest,split)
    legacy=(model,split)==("convnext","test")
    names=a.STATES if model=="histogram" else ("convnext",)
    if legacy:
        old_ids,state=a.read_archive(HERE.parent/"convnext_continuation",manifest)
        states=[state]
    else:
        old_ids,states=a.read_new(HERE/"predictions"/model,manifest,split,names)
    assert ids==old_ids
    masks=[a.quota(np.ones(len(ids),np.int32),state.rank_order).astype(bool) for state in states]
    with gzip.open(HERE/"results"/model/(split+"_decisions.csv.gz"),"rt",newline="") as f:
        rows=iter(csv.DictReader(f))
        for s,(name,state,requested) in enumerate(zip(names,states,masks)):
            stored=HERE/"masks"/split/(f"s{s}.txt" if model=="histogram" else "convnext.txt")
            if stored.is_file():
                assert set(stored.read_text().splitlines())=={key for key,r in zip(ids,requested) if r}
            assert requested.sum()==.3*len(ids)
            for i,key in enumerate(ids):
                r=next(rows)
                assert (r["source_id"],int(r["label"]),r["state"])==(key,labels[i],name)
                assert float(r["first_msp"])==state.score[i]
                assert int(r["first_correct"])==state.first[i]
                assert int(r["requested"])==requested[i]
                assert int(r["requested_by_released"])==masks[0][i]
                assert int(r["common_complete"])==state.valid[:,i].all()
                for j,action in enumerate(a.ACTIONS):
                    assert int(r[action+"_complete"])==state.valid[j,i]
                    assert int(r[action+"_if_requested_correct"])==state.follow[j,i]
                    expected=state.follow[j,i] if requested[i] else state.first[i]
                    assert int(r[action+"_final_correct"])==expected
        assert next(rows,None) is None
    print(f"Verified {model}/{split}: {len(ids) * len(names)} decision rows")


def check_seeds():
    folder=HERE/"results/histogram"
    paired=json.loads((folder/"paired.json").read_text())
    summary=json.loads((folder/"seed_variability.json").read_text())
    for arm,metrics in summary.items():
        for name,fields in metrics.items():
            x=np.array([paired[seed][arm][name]["estimate"] for seed in a.STATES[1:]])
            observed=(x.mean(),x.std(ddof=1),x.min(),x.max())
            np.testing.assert_allclose(observed,[fields[k] for k in ("mean","sd","min","max")],rtol=0,atol=1e-12)


if __name__=="__main__":
    for model in ("histogram","convnext"):
        for split in ("policy","test"):
            check(model,split)
    check_seeds()
