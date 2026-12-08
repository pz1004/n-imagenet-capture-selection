"""Regenerate one chronological ConvNeXt-Base window from an official N-ImageNet archive."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from extensions.convnext.regenerate import load_model
from extensions.dist.regenerate import build_encoder, check_file, encode, source_info
from regeneration.infer import recording_key

SCANS = {"first": "vertical", "continue": "vertical", "horizontal": "horizontal", "square": "variant5"}
FIELDS = ["source_id", "label", "raw_events", "start", "stop", "first_us", "last_us",
          "evaluated", "prediction", "msp"]


def verify_inputs(args):
    previous = json.loads((HERE.parent / "convnext/provenance.json").read_text())
    with (ROOT / "data/input_releases.csv").open(newline="") as stream:
        row = next(r for r in csv.DictReader(stream) if r["model_set"] == "full"
                   and r["kind"] == "event_archive" and r["condition_or_model"] == SCANS[args.window])
    check_file(args.archive, row["sha256"])
    check_file(ROOT / "data/source_index.csv", previous["source_index_sha256"])
    check_file(ROOT / "data/class_map.csv", previous["class_map_sha256"])
    check_file(args.upstream / "train_event_teacher/configs/event_convnext_base.ini",
               previous["checkpoint"]["source_config_sha256"])
    teacher_map = args.upstream / "Datasets/mapping.txt"
    check_file(teacher_map, previous["teacher_index_verification"]["author_mapping_sha256"])
    teacher_labels = {synset: int(label) for label, synset in (line.split() for line in teacher_map.read_text().splitlines())}
    with (ROOT / "data/class_map.csv").open(newline="") as stream:
        if teacher_labels != {r["synset"]: int(r["label"]) for r in csv.DictReader(stream)}:
            raise ValueError("Teacher and study class indices differ")
    return previous["checkpoint"]


@torch.inference_mode()
def generate(args, work):
    checkpoint = verify_inputs(args)
    net = load_model(args.weights, checkpoint).to(device=args.device, memory_format=torch.channels_last)
    encoder = build_encoder(work, HERE.parent / "convnext/encode.cpp")
    records = source_info()
    dest = work / "window"
    dest.mkdir()
    with ZipFile(args.archive) as archive:
        entries = [(recording_key(m.filename), m) for m in archive.infolist() if not m.is_dir()]
        if len(entries) != 50000 or {key for key, _ in entries} != records.keys():
            raise ValueError("Recording and source index differ")
        group = [(key, member) for key, member in entries if records[key][1] == "test"]
        if len(group) != 36000:
            raise ValueError("Unexpected held-out population size")
        if args.source_id:
            ix = next((i for i, (key, _) in enumerate(group) if key == args.source_id), None)
            if ix is None:
                raise ValueError("Source ID is outside the evaluation split")
            begin = ix // args.batch * args.batch
            group = group[begin:begin + args.batch]
        nrows = 1 if args.source_id else len(group)
        array = np.lib.format.open_memmap(dest / "logits.npy", "w+", np.float32, shape=(nrows,1000))
        blank = np.zeros((2,224,224), np.float32)
        block_mode = "second" if args.window == "continue" else "first"

        def encode_one(item):
            key, blob = item
            images, meta = encode(blob, key, [block_mode], encoder)
            available = args.window == "first" or meta[2] - meta[1] == 30000
            return (images[0] if available else blank, meta, available)

        with (dest / "predictions.csv").open("w", newline="") as stream, ThreadPoolExecutor(args.workers) as workers:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            for start in range(0, len(group), args.batch):
                batch = group[start:start + args.batch]
                prepared = list(workers.map(encode_one, [(key, archive.read(m)) for key, m in batch]))
                images = np.stack([image for image, _, _ in prepared])
                good = np.array([available for _, _, available in prepared])
                logits = np.full((len(batch),1000), np.nan, np.float32)
                pred = np.full(len(batch), -1, int)
                msp = np.full(len(batch), np.nan)
                if good.any():
                    scores = net(torch.from_numpy(images).to(device=args.device, memory_format=torch.channels_last))
                    valid = scores.cpu().numpy()[good]
                    if not np.isfinite(valid).all():
                        raise ValueError("Nonfinite evaluated logits")
                    logits[good] = valid
                    pred[good] = valid.argmax(1)
                    msp[good] = 1 / np.exp(valid.astype(float) - valid.max(1, keepdims=True)).sum(1)
                for j, (key, _) in enumerate(batch):
                    if args.source_id and key != args.source_id:
                        continue
                    _, meta, ok = prepared[j]
                    writer.writerow([key, records[key][0], *meta, int(ok), pred[j], msp[j] if ok else ""])
                    array[0 if args.source_id else start+j] = logits[j]
        array.flush()
        del array
    dest.rename(args.output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("window", choices=tuple(SCANS))
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--upstream", type=Path, required=True, help="Pinned event2rgb-distillation checkout")
    ap.add_argument("--output", type=Path, required=True, help="New output directory")
    ap.add_argument("--source-id", help="Regenerate one source in its original minibatch")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.output.exists() or min(args.workers,args.batch) < 1:
        ap.error("Choose a new destination and positive batch and worker counts")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        generate(args, Path(temp))
