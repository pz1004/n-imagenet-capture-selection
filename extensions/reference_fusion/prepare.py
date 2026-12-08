"""Verify the v1.8.0 reference release and derive aligned probability averages."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

BLOCKS = ("first", "continue", "horizontal", "square")
ROOT = "extensions/reference_adaptation"
PREFIX = ROOT + "/predictions"
STATES = ("released", "seed1", "seed2", "seed3", "seed4", "seed5", "convnext")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def read_rows(archive, member):
    with archive.open(member) as stream:
        raw = gzip.GzipFile(fileobj=stream) if member.endswith(".gz") else stream
        with io.TextIOWrapper(raw) as text:
            yield from csv.DictReader(text)


def read_json(archive, path):
    return json.loads(archive.read(path))


def manifest(archive, split):
    classes = {r["synset"]: int(r["label"]) for r in read_rows(archive, "data/class_map.csv")}
    assert sorted(classes.values()) == list(range(1000))
    rows = list(read_rows(archive, ROOT + "/inputs/split_manifest.csv"))
    assert len(rows) == len({r["source_id"] for r in rows}) == 45000
    assert all(classes[r["source_id"].split("/")[0]] == int(r["label"]) for r in rows)
    group = "test" if split == "test" else "calibration"
    rows = [r for r in rows if r["split"] == group]
    rows.sort(key=lambda r: (int(r["label"]), hashlib.sha256(("split/" + r["source_id"]).encode()).digest()[:8], r["source_id"]))
    labels = np.array([int(r["label"]) for r in rows])
    np.testing.assert_array_equal(labels, np.repeat(np.arange(100, 1000), 40 if split == "test" else 10))
    if split == "policy":
        rows = [r for j, r in enumerate(rows) if j % 10 >= 5]
    return np.array([r["source_id"] for r in rows]), np.array([int(r["label"]) for r in rows], dtype=np.int16)


def load_meta(archive, family, split, ids, labels):
    metadata = {}
    states = STATES[:-1] if family == "histogram" else STATES[-1:]
    for block in BLOCKS:
        prefix = f"{PREFIX}/{family}/{split}/{block}/"
        receipt = read_json(archive, prefix + "receipt.json")["files"]
        csv_name = next(k for k in receipt if k.endswith((".csv", ".csv.gz")))
        raw = archive.read(prefix + csv_name)
        assert hashlib.sha256(raw).hexdigest() == receipt[csv_name]
        table = list(read_rows(archive, prefix + csv_name))
        by_id = {r["source_id"]: j for j, r in enumerate(table)}
        assert len(ids) == len(table) == len(by_id)
        order = np.array([by_id[i] for i in ids])
        rows = [table[j] for j in order]
        np.testing.assert_array_equal(labels, [int(r["label"]) for r in rows])
        valid = np.array([r["evaluated"].lower() in ("1", "true") for r in rows])
        n = np.array([int(r["stop"]) - int(r["start"]) for r in rows])
        if block == "first":
            assert valid.all() and n.min() > 0 and n.max() == 30000
        else:
            np.testing.assert_array_equal(valid, n == 30000)
        metadata[block] = {"order": order, "receipt": receipt, "valid": valid}
        for j, state in enumerate(states):
            ckey, mkey = (f"s{j}_class", f"s{j}_msp") if f"s{j}_class" in rows[0] else ("prediction", "msp")
            pred = np.array([int(r[ckey]) if v else -1 for r, v in zip(rows, valid)], np.int16)
            msp = np.array([float(r[mkey]) if v else 0.0 for r, v in zip(rows, valid)])
            assert ((pred[valid] >= 0) & (pred[valid] < 1000)).all() and np.isfinite(msp).all()
            name = "logits.npy" if "logits.npy" in receipt else f"logits_s{j}.npy"
            metadata[block][state] = (pred, msp, name)
    return metadata


def check_replacement(archive, family, meta, ids, labels):
    paths = ROOT + "/results/" + family
    counts = read_json(archive, paths + "/test_counts.json")
    maps = {state: {} for state in counts}
    for r in read_rows(archive, paths + "/test_decisions.csv.gz"):
        maps[r["state"]][r["source_id"]] = int(r["requested"])
    for state in counts:
        fc, ms, _ = meta["first"][state]
        first = fc == labels
        request = np.zeros(len(ids), dtype=bool)
        request[np.argsort(ms, kind="stable")[:10800]] = True
        assert len(maps[state]) == len(ids)
        np.testing.assert_array_equal(request, [maps[state][k] for k in ids])
        assert first.sum() == counts[state]["first_correct_all"]
        for block in BLOCKS[1:]:
            valid = meta[block]["valid"]
            correct = np.where(request & valid, meta[block][state][0] == labels, first)
            rr = counts[state]["actions"][block]
            assert (request & valid).sum() == rr["requests_complete"]
            assert correct.sum() == rr["directed"]["correct"]
            assert (correct & ~first).sum() == rr["directed"]["rescued"]
            assert (first & ~correct).sum() == rr["directed"]["lost"]


def load_logits(archives, meta, family, split, block, state):
    pred, score, name = meta[block][state]
    member = f"{PREFIX}/{family}/{split}/{block}/{name}"
    raw = archives[block].read(member)
    assert hashlib.sha256(raw).hexdigest() == meta[block]["receipt"][name]
    array = np.load(io.BytesIO(raw), allow_pickle=False)
    assert array.dtype == np.float32 and array.shape == (len(pred), 1000)
    return array[meta[block]["order"]]


def probs(logits):
    ex = np.exp(logits.astype(np.float64) - logits.max(axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)


def prepare(assets, dest):
    dest.mkdir(parents=True, exist_ok=True)
    sums = {}
    for row in (assets / "SHA256SUMS-v1.8.0.txt").read_text().splitlines():
        expected, nm = row.split()
        with (assets / nm).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        assert actual == expected, nm
        sums[nm] = actual
    assert len(sums) == 5
    main = ZipFile(assets / "capture-selection-results-v1.8.0.zip")
    archives = {b: ZipFile(assets / f"reference-{b}-logits-v1.8.0.zip") for b in BLOCKS}
    splits = {split: manifest(main, split) for split in ("policy", "test")}
    assert set(splits["test"][0]).isdisjoint(splits["policy"][0])
    data = {}
    for family in ("histogram", "convnext"):
        for split, (ids, y) in splits.items():
            data[family, split] = load_meta(main, family, split, ids, y)
            if split == "test":
                check_replacement(main, family, data[family, split], ids, y)
    print("Verified source IDs, labels, masks, seven released request lists and all 21 replacement counts", flush=True)
    maxdiff = 0.0
    for split, (ids, y) in splits.items():
        np.savez_compressed(dest / (split + "_sources.npz"), source_id=ids, label=y)
        for state in STATES:
            family = "convnext" if state == "convnext" else "histogram"
            meta = data[family, split]
            first = load_logits(archives, meta, family, split, "first", state)
            out = {"pred": [], "msp": [], "complete": [], "average": []}
            for block in BLOCKS:
                logits = first if block == "first" else load_logits(archives, meta, family, split, block, state)
                valid = meta[block]["valid"]
                pred, score, _ = meta[block][state]
                np.testing.assert_array_equal(np.isfinite(logits).all(axis=1), valid)
                if (~valid).any():
                    assert np.isnan(logits[~valid]).all()
                out["pred"].append(pred)
                out["msp"].append(score)
                out["complete"].append(valid)
                averaged = meta["first"][state][0].copy()
                for rows in np.array_split(np.flatnonzero(valid), (len(valid) + 511) // 512):
                    pr = probs(logits[rows])
                    np.testing.assert_array_equal(pr.argmax(axis=1), pred[rows])
                    diff = float(np.max(np.abs(pr.max(axis=1) - score[rows])))
                    maxdiff = max(diff, maxdiff)
                    assert diff < 2e-6, (state, split, block, diff)
                    if block != "first":
                        averaged[rows] = (pr + probs(first[rows])).argmax(axis=1)
                if block != "first":
                    out["average"].append(averaged)
            np.savez_compressed(dest / f"{state}_{split}.npz", **{k: np.stack(v) for k, v in out.items()})
            print("Verified released logits and scored probability mean", state, split, flush=True)
    write_json(dest / "input_verification.json", {"protocol_sha256": hashlib.sha256(Path(__file__).with_name("PROTOCOL.md").read_bytes()).hexdigest(),
        "release_sha256": sums, "policy_sources": 4500, "test_sources": 36000, "class_map": 1000, "replacement_comparisons_verified": 21,
        "all_seven_request_lists_verified": True, "maximum_logit_to_published_msp_absolute_error": maxdiff})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.assets, args.output)
