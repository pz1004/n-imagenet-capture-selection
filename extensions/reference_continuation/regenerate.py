"""Regenerate reference-prefix, continuation and source-hashed Histogram windows."""

import argparse
import csv
import io
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "regeneration"))
from infer import DATA, channel_indices, classifier, csv_rows, hashed, recording_key, scores, verify_file


MODES = {
    "first": "vertical",
    "continue": "vertical",
    "hash_continue": "vertical",
    "horizontal": "horizontal",
    "square": "variant5",
    "hash_vertical": "vertical",
    "hash_square": "variant5",
}
HASH_CROPS = ("hash_vertical", "hash_square")
N = 30000


def prepare(blob, key, mode):
    with np.load(io.BytesIO(blob), allow_pickle=False) as f:
        events = f["event_data"].reshape(-1)
    n = len(events)
    if not n:
        raise ValueError(f"Empty recording for {key}")
    size = min(n, N)
    if mode in (*HASH_CROPS, "hash_continue"):
        start = (hashed("crop/" + key) * (n - size + 1)) >> 64
        if mode == "hash_continue":
            start += size
    else:
        start = size if mode == "continue" else 0
    stop = min(n, start + N)
    part = events[start:stop]
    t = part["t"].astype(np.int64)
    evaluated = len(part) == N or mode in ("first", *HASH_CROPS)
    meta = (n, start, stop, int(t[0]) if len(t) else -1, int(t[-1]) if len(t) else -1, evaluated)
    if not evaluated:
        return meta, None
    if np.any(t[1:] < t[:-1]):
        raise ValueError(f"Timestamp reversal in the selected window for {key}")
    pixels = channel_indices(part, key)
    counts = np.bincount(pixels, minlength=2 * 224 * 224)
    return meta, counts.astype(np.float32).reshape(2, 224, 224)


def generate(args, tmp):
    release = {
        (r["kind"], r["condition_or_model"]): r
        for r in csv_rows(DATA / "input_releases.csv")
        if r["model_set"] == "full"
    }
    archive_info = release["event_archive", MODES[args.mode]]
    verify_file(args.archive, archive_info)
    model = classifier(args.weights, "histogram", release["checkpoint", "histogram"], 1000, args.device)
    labels = {
        r["source_id"]: int(r["label"])
        for r in csv_rows(DATA / "source_index.csv")
        if r["cohort"] == "full" and r["split"] == args.split
    }
    with zipfile.ZipFile(args.archive) as archive:
        entries = [(recording_key(m.filename), m) for m in archive.infolist() if not m.is_dir()]
        ids = [key for key, _ in entries if key is not None]
        if len(ids) != 50000 or len(set(ids)) != 50000 or not labels.keys() <= set(ids):
            raise ValueError("Archive identities differ from the frozen population")
        group = [(k, m) for k, m in entries if k in labels]
        if args.source_id is not None:
            positions = [i for i, (k, _) in enumerate(group) if k == args.source_id]
            if not positions:
                raise ValueError("Requested source absent from the selected split")
            batch_start = positions[0] // args.batch_size * args.batch_size
            group = group[batch_start : batch_start + args.batch_size]
        if not group:
            raise ValueError("Requested source absent from the selected split")
        arrays = np.lib.format.open_memmap(
            tmp / "logits.npy", "w+", np.float32, shape=(1 if args.source_id else len(group), 1000)
        )
        with (tmp / "predictions.csv").open("w", newline="") as stream, torch.inference_mode():
            writer = csv.writer(stream)
            if args.mode in HASH_CROPS:
                writer.writerow(
                    [
                        "source_id",
                        "label",
                        "split",
                        "raw_events",
                        "used_events",
                        "first_used_us",
                        "last_used_us",
                        "prediction",
                        "msp",
                    ]
                )
            else:
                writer.writerow(
                    [
                        "source_id",
                        "label",
                        "raw_events",
                        "start",
                        "stop",
                        "first_us",
                        "last_us",
                        "evaluated",
                        "prediction",
                        "msp",
                    ]
                )
            blank = np.zeros((2, 224, 224), dtype=np.float32)
            for begin in range(0, len(group), args.batch_size):
                chunk = group[begin : begin + args.batch_size]
                batch = [prepare(archive.read(m), k, args.mode) for k, m in chunk]
                valid = np.array([b[1] is not None for b in batch])
                logits = np.full((len(batch), 1000), np.nan, dtype=np.float32)
                pred = np.full(len(batch), -1, dtype=int)
                msp = np.full(len(batch), np.nan)
                if valid.any():
                    images = np.stack([b[1] if b[1] is not None else blank for b in batch])
                    z = model(torch.from_numpy(images).to(args.device)).cpu().numpy()[valid]
                    if not np.isfinite(z).all():
                        raise ValueError("Nonfinite model output")
                    logits[valid] = z
                    pred[valid] = z.argmax(1)
                    msp[valid] = scores(z)["msp"]
                if args.source_id is None:
                    arrays[begin : begin + len(chunk)] = logits
                for i, (k, _) in enumerate(chunk):
                    if args.source_id is not None:
                        if k != args.source_id:
                            continue
                        arrays[0] = logits[i]
                    n, start, stop, t0, t1, ok = batch[i][0]
                    fields = (
                        [args.split, n, stop - start, t0, t1]
                        if args.mode in HASH_CROPS
                        else [n, start, stop, t0, t1, int(ok)]
                    )
                    writer.writerow([k, labels[k], *fields, pred[i], msp[i] if ok else ""])
        arrays.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=tuple(MODES))
    parser.add_argument("--split", choices=("calibration", "test"), default="test")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New destination directory")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--source-id", help="Process one photograph as a smoke test")
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1:
        parser.error("Choose a new destination directory and a positive batch size")
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as stage:
        tmp = Path(stage) / "inference"
        tmp.mkdir()
        generate(args, tmp)
        tmp.rename(args.output)


if __name__ == "__main__":
    main()
