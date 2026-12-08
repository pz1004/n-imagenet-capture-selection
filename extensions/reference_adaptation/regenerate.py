"""Regenerate one chronological window for a released or adapted classifier from an upstream recording archive."""
import argparse
import csv
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from extensions.reference_continuation.regenerate import prepare
from extensions.convnext_continuation.regenerate import verify_inputs
from extensions.convnext.regenerate import load_model
from extensions.dist.regenerate import build_encoder, encode
from regeneration.infer import classifier, csv_rows, recording_key, verify_file
from analyze_paired import ordered_ids

CONDITION = {"first": "vertical", "continue": "vertical", "horizontal": "horizontal", "square": "variant5"}


def histogram(args, records):
    condition = CONDITION[args.window]
    verify_file(args.archive, records["event_archive", condition])
    model = classifier(args.weights, "histogram", records["checkpoint", "histogram"], 1000, args.device)
    if args.seed:
        state = "square" if condition == "variant5" else condition
        file = HERE / "states" / state / f"seed{args.seed}.pt"
        with (HERE / "provenance/state_hashes.json").open() as stream:
            manifest = json.load(stream)
        verify_file(file, {"sha256":manifest[state][str(args.seed)], "size_bytes":file.stat().st_size})
        params = torch.load(file, map_location="cpu", weights_only=True)
        layers = {name for name, layer in model.named_modules() if isinstance(layer, torch.nn.BatchNorm2d)}
        expected = {key for key in model.state_dict() if key.rsplit(".",1)[0] in layers}
        if expected != params.keys():
            raise ValueError("Adapted state and frozen architecture differ")
        model.load_state_dict(params, strict=False)
    return model.eval(), lambda key, blob: prepare(blob, key, args.window)


def convnext(args, tmp):
    if args.seed or args.upstream is None:
        raise ValueError("Choose seed 0 and supply the upstream ConvNeXt repository")
    checkpoint = verify_inputs(SimpleNamespace(window=args.window, archive=args.archive, upstream=args.upstream))
    model = load_model(args.weights, checkpoint).to(device=args.device, memory_format=torch.channels_last)
    encoder = build_encoder(tmp, ROOT / "extensions/convnext/encode.cpp")
    block = "second" if args.window == "continue" else "first"
    def prepare_dist(key, blob):
        x, meta = encode(blob, key, [block], encoder)
        available = args.window == "first" or meta[2] - meta[1] == 30000
        return (*meta,available), x[0] if available else None
    return model.eval(), prepare_dist


@torch.inference_mode()
def run(args, work):
    manifest = HERE / "inputs/split_manifest.csv"
    ids, labels = ordered_ids(manifest,args.split)
    label = dict(zip(ids,labels))
    index = csv_rows(ROOT / "data/source_index.csv")
    source = {r["source_id"]:int(r["label"]) for r in index}
    classes = {r["synset"]:int(r["label"]) for r in csv_rows(ROOT / "data/class_map.csv")}
    if any(source[k] != v or classes[k.split("/")[0]] != v for k,v in label.items()):
        raise ValueError("Frozen source, class and label mapping disagree")
    if args.model == "histogram":
        records = {(r["kind"],r["condition_or_model"]):r for r in csv_rows(ROOT / "data/input_releases.csv")
                   if r["model_set"] == "full"}
        model, encoder = histogram(args,records)
    else:
        torch.set_float32_matmul_precision("high")
        model, encoder = convnext(args,work)
    dest = work / "out"
    dest.mkdir()
    with ZipFile(args.archive) as z, ThreadPoolExecutor(args.workers) as pool:
        entries = [(recording_key(i.filename),i) for i in z.infolist() if not i.is_dir()]
        if len(entries) != 50000 or {k for k,i in entries} != source.keys():
            raise ValueError("Upstream archive source inventory differs")
        group = [(k,i) for k,i in entries if k in label]
        if args.source_id:
            ix = next((i for i,(k,m) in enumerate(group) if k==args.source_id),None)
            if ix is None:
                raise ValueError("Source outside chosen split")
            first = ix // 32 * 32
            group = group[first:first+32]
        n = 1 if args.source_id else len(group)
        logits = np.lib.format.open_memmap(dest / "logits.npy","w+",np.float32,(n,1000))
        blank = np.zeros((2,224,224),np.float32)
        with (dest / "predictions.csv").open("w",newline="") as stream:
            w=csv.writer(stream)
            w.writerow(["source_id","label","raw_events","start","stop","first_us","last_us","evaluated","prediction","msp"])
            for start in range(0,len(group),32):
                batch=group[start:start+32]
                prepared=list(pool.map(encoder,[k for k,m in batch],[z.read(m) for k,m in batch]))
                available = np.array([bool(meta[-1]) for meta,image in prepared])
                x=torch.from_numpy(np.stack([im if im is not None else blank for meta,im in prepared])).to(args.device)
                if args.model=="convnext":
                    x=x.to(memory_format=torch.channels_last)
                values=model(x).cpu().numpy()
                if not np.isfinite(values[available]).all():
                    raise ValueError("Nonfinite logits on a complete block")
                values[~available]=np.nan
                for j,((key,m),(meta,_)) in enumerate(zip(batch,prepared)):
                    if args.source_id and args.source_id!=key:
                        continue
                    s=values[j]
                    logits[0 if args.source_id else start+j]=s
                    prediction=int(s.argmax()) if available[j] else -1
                    msp=1./np.exp(s.astype(float)-s.max()).sum() if available[j] else ""
                    w.writerow([key,label[key],*meta[:-1],int(available[j]),prediction,msp])
        logits.flush()
        del logits
    dest.rename(args.output)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model",choices=("histogram","convnext"))
    ap.add_argument("split",choices=("policy","test"))
    ap.add_argument("window",choices=tuple(CONDITION))
    ap.add_argument("--seed",type=int,choices=range(6),default=0)
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--weights",type=Path,required=True)
    ap.add_argument("--upstream",type=Path,help="Pinned event2rgb-distillation checkout for ConvNeXt")
    ap.add_argument("--output",type=Path,required=True,help="New destination")
    ap.add_argument("--source-id",help="Regenerate one photograph in its original minibatch")
    ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers",type=int,default=6)
    args=ap.parse_args()
    if args.output.exists() or args.workers<1:
        ap.error("Choose a new output directory and positive worker count")
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        run(args,Path(tmp))
