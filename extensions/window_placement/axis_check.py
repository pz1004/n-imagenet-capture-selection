"""Measure apparent motion axes on outcome-blind calibration prefixes."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
HEIGHT, WIDTH = 480, 640
PAD = 7
DELTAS = (1, -1, 2, -2, 4, -4, 8, -8, 12, -12)
MODES = {"vertical": 6, "horizontal": 7, "square": 3}
KEYS = [
    "source_id",
    "known_recording",
    "events",
    "duration_us",
    "estimate",
    "vertical_gain_fraction",
    "horizontal_gain_fraction",
]


def sources(root):
    with (root / "data/source_index.csv").open() as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if r["cohort"] == "full" and r["split"] == "calibration"
        ]
    rows.sort(
        key=lambda r: (
            int(r["label"]),
            hashlib.sha256(("split/" + r["source_id"]).encode()).digest()[:8],
            r["source_id"],
        )
    )
    assert len(rows) == 9000
    chosen = rows[::10]
    assert [int(r["label"]) for r in chosen] == list(range(100, 1000))
    assert all(
        rows[i]["label"] == rows[i // 10 * 10]["label"] for i in range(len(rows))
    )
    return [r["source_id"] for r in chosen]


def sharpness(x, y, polarity):
    keep = (x >= PAD) & (x < WIDTH - PAD) & (y >= PAD) & (y < HEIGHT - PAD)
    address = x[keep] + WIDTH * (y[keep] + HEIGHT * polarity[keep])
    counts = np.bincount(address, minlength=2 * HEIGHT * WIDTH).reshape(2, -1)
    number = counts.sum(axis=1)
    squares = np.einsum("ij,ij->i", counts, counts)
    return (squares / np.maximum(number, 1) ** 2).sum()


def estimate(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as recording:
        assert recording.files == ["event_data"]
        events = recording["event_data"].reshape(-1)[:30000]
    assert events.dtype.names == ("x", "y", "t", "p")
    x, y, t, p = (events[k].astype(np.int32) for k in events.dtype.names)
    assert len(t) and np.all(t[1:] >= t[:-1])
    assert x.min() >= 0 and x.max() < WIDTH and y.min() >= 0 and y.max() < HEIGHT
    assert np.logical_or(p == 0, p == 1).all()
    duration = int(t[-1] - t[0])
    if duration == 0:
        return (len(t), duration, "ambiguous", 0.0, 0.0)
    bins = np.minimum((t - t[0]) * 8 // duration, 7)
    scores = {"vertical": [], "horizontal": []}
    static = sharpness(x, y, p)
    for delta in DELTAS:
        # Align the temporal midpoint of each bin to the midpoint of the prefix.
        shifts = np.rint((np.arange(8) / 8 - 7 / 16) * delta).astype(np.int32)[bins]
        scores["vertical"].append(sharpness(x, y - shifts, p))
        scores["horizontal"].append(sharpness(x - shifts, y, p))
    gains = np.array(
        [
            max(scores[axis]) / static - 1 if static else 0
            for axis in ("vertical", "horizontal")
        ]
    )
    winner = int(gains.argmax())
    axis = ("vertical", "horizontal")[winner]
    if gains[winner] < 0.03 or gains[winner] - gains[1 - winner] < 0.15 * gains[winner]:
        axis = "ambiguous"
    return len(t), duration, axis, *gains


def process(archives, axis, ids, workers):
    path = archives / f"extracted_val_mode_{MODES[axis]}.zip"
    with zipfile.ZipFile(path) as archive:
        relevant = {
            "/".join(Path(n).with_suffix("").parts[-2:]): n
            for n in archive.namelist()
            if n.endswith(".npz")
        }
        sidecars = Counter(
            Path(n).suffix
            for n in archive.namelist()
            if not n.endswith("/") and not n.endswith(".npz")
        )
        assert len(relevant) == 50000 and all(i in relevant for i in ids)
        # Bounded batches avoid keeping all recordings in memory.
        records = []
        with ThreadPoolExecutor(workers) as pool:
            for i in range(0, len(ids), 16):
                keys = ids[i : i + 16]
                blobs = [archive.read(relevant[k]) for k in keys]
                for key, measured in zip(keys, pool.map(estimate, blobs)):
                    records.append(dict(zip(KEYS, (key, axis, *measured))))
    return records, {
        "recording_members": len(relevant),
        "other_files_by_suffix": dict(sidecars),
    }


def inventory_square(archives, first_source):
    """Check release metadata without making a square-axis estimate."""
    with zipfile.ZipFile(archives / "extracted_val_mode_3.zip") as archive:
        members = [name for name in archive.namelist() if not name.endswith("/")]
        samples = [name for name in members if name.endswith(".npz")]
        other = Counter(
            Path(name).suffix for name in members if not name.endswith(".npz")
        )
        assert len(samples) == 50000
        [sample] = [
            name for name in samples if name.endswith("/" + first_source + ".npz")
        ]
        with np.load(io.BytesIO(archive.read(sample)), allow_pickle=False) as source:
            assert source.files == ["event_data"] and source[
                "event_data"
            ].dtype.names == ("x", "y", "t", "p")
        return {
            "recording_members": len(samples),
            "other_files_by_suffix": dict(other),
            "inspected_npz_schema": True,
        }


def summarize(records):
    outputs = {}
    for axis in MODES:
        selected = [r for r in records if r["known_recording"] == axis]
        if not selected:
            continue
        counts = dict(Counter(r["estimate"] for r in selected))
        n = len(selected)
        decisive = n - counts.get("ambiguous", 0)
        result = {"n": n, "counts": counts, "coverage": decisive / n}
        if axis != "square":
            result["agreement_given_decisive"] = (
                counts.get(axis, 0) / decisive if decisive else 0
            )
        outputs[axis] = result
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--verify-archives",
        action="store_true",
        help="Verify the three raw release ZIP digests",
    )
    args = parser.parse_args()
    receipt = json.loads((HERE / "provenance.json").read_text())
    assert (
        hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
        == receipt["protocol_sha256"]
    )
    assert (
        hashlib.sha256((args.repo / "data/source_index.csv").read_bytes()).hexdigest()
        == receipt["inputs_sha256"]["data/source_index.csv"]
    )
    if args.verify_archives:
        raw_digests = json.loads((HERE / "results/archive_sources.json").read_text())
        for item in raw_digests["archives"]:
            with (args.archives / item["file"]).open("rb") as stream:
                assert (
                    hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"]
                ), item["file"]

    ids = sources(args.repo)
    digest = hashlib.sha256("".join(s + "\n" for s in ids).encode()).hexdigest()
    records = []
    schemas = {}
    for name in ("vertical", "horizontal"):
        rows, schemas[name] = process(args.archives, name, ids, args.workers)
        records.extend(rows)
        print(name, summarize(rows), flush=True)
    known = summarize(records)
    passed = all(
        r["coverage"] >= 0.75 and r["agreement_given_decisive"] >= 0.8
        for r in known.values()
    )
    if passed:
        rows, schemas["square"] = process(args.archives, "square", ids, args.workers)
        records.extend(rows)
    else:
        schemas["square"] = inventory_square(args.archives, ids[0])
    report = {
        "calibration_sources_sha256": digest,
        "archive_inventory": schemas,
        "npz_keys": ["event_data"],
        "event_fields": ["x", "y", "t", "p"],
        "known_axis_gate_passed": passed,
        "by_recording": summarize(records),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        stage = Path(tmp)
        with (stage / "calibration_axes.csv.gz").open("wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as zipped:
                with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as text:
                    writer = csv.DictWriter(text, fieldnames=KEYS, lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(records)
        (stage / "axis_check.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        for f in stage.iterdir():
            f.replace(args.output / f.name)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
