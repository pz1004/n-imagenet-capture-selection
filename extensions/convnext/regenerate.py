"""Regenerate ConvNeXt-Base logits from the released checkpoint and a physical scan archive."""
import argparse
import csv
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch
import torchvision

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from extensions.dist.regenerate import build_encoder, check_file, encode, source_info
from regeneration.infer import recording_key


def load_model(weights, checkpoint):
    check_file(weights, checkpoint["sha256"])
    saved = torch.load(weights, weights_only=True, map_location="cpu")
    model = torchvision.models.convnext_base(weights=None, num_classes=1000)
    model.features[0][0] = torch.nn.Conv2d(2, 128, kernel_size=4, stride=4)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.eval()


@torch.inference_mode()
def run(args, temporary):
    pins = json.loads((HERE / "provenance.json").read_text())
    spec = pins["conditions"][args.condition]["archive"]
    archive = args.archives / spec["filename"]
    check_file(archive, spec["sha256"])
    check_file(ROOT / "data/class_map.csv", pins["class_map_sha256"])
    check_file(ROOT / "data/source_index.csv", pins["source_index_sha256"])
    check_file(args.upstream / "train_event_teacher/configs/event_convnext_base.ini",
               pins["checkpoint"]["source_config_sha256"])
    mapping = args.upstream / "Datasets/mapping.txt"
    check_file(mapping, pins["teacher_index_verification"]["author_mapping_sha256"])
    teacher_labels = {s: int(n) for n, s in (line.split() for line in mapping.read_text().splitlines())}
    with (ROOT / "data/class_map.csv").open(newline="") as f:
        if teacher_labels != {r["synset"]: int(r["label"]) for r in csv.DictReader(f)}:
            raise ValueError("Teacher class mapping differs from the release")
    records = source_info()
    model = load_model(args.weights, pins["checkpoint"]).to(device=args.device,
                                                            memory_format=torch.channels_last)
    library = build_encoder(temporary, HERE / "encode.cpp")
    work = temporary / "condition"
    work.mkdir()
    with ZipFile(archive) as z:
        members = [(recording_key(f.filename), f) for f in z.infolist() if not f.is_dir()]
        if len(members) != len(records) or {k for k, _ in members} != set(records):
            raise ValueError("Duplicate or missing archive source IDs")
        entries = [(k, f) for k, f in members if args.condition == "original" or records[k][1] != "pilot_excluded"]
        if args.source:
            entries = [(k, f) for k, f in entries if k == args.source]
        if not entries:
            raise ValueError("No matching source for this condition")
        full_scores = np.lib.format.open_memmap(work / "logits.npy", "w+", np.float32, shape=(len(entries), 1000))
        def encode_source(key_blob):
            key, blob = key_blob
            return encode(blob, key, ["hash"], library)

        correct = 0
        with (work / "predictions.csv").open("w", newline="") as stream, ThreadPoolExecutor(args.workers) as pool:
            writer = csv.writer(stream)
            writer.writerow(["source_id", "label", "split", "raw_events", "crop_start", "crop_stop",
                             "first_used_us", "last_used_us", "prediction", "msp"])
            for start in range(0, len(entries), args.batch):
                batch = entries[start:start + args.batch]
                encoded = list(pool.map(encode_source, [(key, z.read(info)) for key, info in batch]))
                samples = torch.from_numpy(np.stack([images[0] for images, _ in encoded]))
                scores = model(samples.to(device=args.device, memory_format=torch.channels_last)).cpu().numpy()
                if scores.shape != (len(batch), 1000) or not np.isfinite(scores).all():
                    raise ValueError(f"Invalid output at source row {start}")
                full_scores[start:start + len(batch)] = scores
                pred = scores.argmax(1)
                msp = 1 / np.exp(scores.astype(np.float64) - scores.max(1, keepdims=True)).sum(1)
                for j, (key, _) in enumerate(batch):
                    label, split = records[key]
                    writer.writerow([key, label, split, *encoded[j][1], int(pred[j]), float(msp[j])])
                    correct += int(pred[j] == label)
        full_scores.flush()
        del full_scores
    settings = {"condition": args.condition, "n": len(entries), "correct": correct,
                "batch": args.batch, "device": args.device, "torch": str(torch.__version__),
                "checkpoint_sha256": pins["checkpoint"]["sha256"], "archive_sha256": spec["sha256"]}
    if not args.source and args.condition == "original" and abs(correct / 500 - 52.42) > 1.0:
        raise ValueError(f"Original verification gate failed ({correct}/50,000 correct)")
    (work / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    work.rename(args.output)
    print(json.dumps(settings))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=["original", "vertical", "variant5"])
    parser.add_argument("--archives", type=Path, required=True, help="Directory containing official event ZIPs")
    parser.add_argument("--weights", type=Path, required=True, help="Two-channel event teacher convnext_B_dist.tar")
    parser.add_argument("--upstream", type=Path, required=True, help="Authors' event2rgb-distillation checkout")
    parser.add_argument("--output", type=Path, required=True, help="New directory for one condition")
    parser.add_argument("--source", help="Optional source_id for a one-image test")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.output.exists() or min(args.batch, args.workers) < 1:
        parser.error("Provide a new output directory and positive batch and worker counts")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        run(args, Path(temporary))
