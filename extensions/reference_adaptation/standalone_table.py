"""Recreate and verify the standalone accuracy table from the aligned source-level correctness bits."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rows(directory):
    design = json.loads((directory / "standalone_design.json").read_text())
    with np.load(directory / "standalone_source_bits.npz", allow_pickle=False) as bits:
        ids, labels = bits["source_id"],bits["label"]
        assert len(ids)==len(set(ids))==36000
        np.testing.assert_array_equal(labels,np.repeat(np.arange(100,1000),40))
        rebuilt = []
        for i, desc in enumerate(design["rows"]):
            keep=np.unpackbits(bits[f"r{i}_eligible"],count=len(ids)).astype(bool)
            row=dict(desc["metadata"])
            row["n_photographs"]=int(keep.sum())
            for name in desc["columns"]:
                correct=np.unpackbits(bits[f"r{i}_"+name],count=len(ids),axis=1)
                row[name+"_pct"]=float(100*correct[:,keep].mean())
            rebuilt.append(row)
    return design["fields"], rebuilt


def replay(directory, output=None):
    fields, table = rows(directory)
    with (directory / "standalone_recording_conditions.csv").open(newline="") as stream:
        expected=list(csv.DictReader(stream))
    assert len(table)==len(expected)
    for new,existing in zip(table,expected):
        assert all(str(new.get(k,""))==existing[k] for k in fields)
    if output is not None:
        with output.open("x",newline="") as stream:
            writer=csv.DictWriter(stream,fields)
            writer.writeheader()
            writer.writerows(table)
    print(f"Verified {len(table)} standalone recording-condition rows.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,help="Write a new standalone CSV at this path")
    args=p.parse_args()
    replay(HERE/"results/histogram",args.output)
