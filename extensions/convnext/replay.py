"""Replay the 30% square allocation from saved predictions or from inference logits."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
RESULTS = HERE / "results"
SCHEMES = {"within": 2026112605, "whole_class": 2026112606}
N_TEST = 36000
QUOTA = 10800
COLUMNS = (
    "vertical_accuracy_pct", "square_accuracy_pct", "directed_accuracy_pct",
    "uniform_expected_accuracy_pct", "directed_gain_over_vertical_pp",
    "uniform_expected_gain_over_vertical_pp", "directed_minus_uniform_pp",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_order(source, records):
    key = hashlib.sha256(("split/" + source).encode()).digest()[:8]
    return records[source][0], key, source


def load_cohort(pins):
    path = REPOSITORY / "data/source_index.csv"
    if sha256(path) != pins["source_index_sha256"]:
        raise ValueError("Frozen source index changed")
    with path.open(newline="") as stream:
        records = {row["source_id"]: (int(row["label"]), row["split"] if row["cohort"] == "full"
                                     else "pilot_excluded") for row in csv.DictReader(stream)}
    test = sorted((key for key, (_, split) in records.items() if split == "test"),
                  key=lambda key: source_order(key, records))
    labels = np.array([records[key][0] for key in test])
    if len(records) != 50000 or len(test) != N_TEST or not np.array_equal(
            np.unique(labels, return_counts=True)[1], np.full(900, 40)):
        raise ValueError("The source assignments do not match the frozen cohort")
    return records, test, labels


def load_scan(folder, condition, records, pins, check_digest):
    hashes = pins["conditions"][condition]["prediction_files"]
    if check_digest:
        for name, expected in hashes.items():
            if sha256(folder / name) != expected:
                raise ValueError(f"{condition}/{name} differs from the release")
    with (folder / "predictions.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = [row["source_id"] for row in rows]
    expected_keys = {key for key, (_, split) in records.items()
                     if condition == "original" or split != "pilot_excluded"}
    if len(rows) != len(expected_keys) or set(keys) != expected_keys:
        raise ValueError(f"Unequal or duplicate source IDs for {condition}")
    if any((int(r["label"]), r["split"]) != records[r["source_id"]] for r in rows):
        raise ValueError(f"Source labels or split differ for {condition}")
    logits = np.load(folder / "logits.npy", mmap_mode="r", allow_pickle=False)
    if logits.shape != (len(rows), 1000) or logits.dtype != np.float32:
        raise ValueError(f"Unexpected logit shape or dtype for {condition}")
    prediction = np.empty(len(rows), dtype=int)
    confidence = np.empty(len(rows))
    for start in range(0, len(rows), 512):
        group = slice(start, start + 512)
        z = np.array(logits[group], dtype=np.float64)
        if not np.isfinite(z).all():
            raise ValueError(f"Nonfinite logits for {condition}")
        prediction[group] = z.argmax(axis=1)
        confidence[group] = 1 / np.exp(z - z.max(axis=1, keepdims=True)).sum(axis=1)
    np.testing.assert_array_equal(prediction, [int(r["prediction"]) for r in rows])
    np.testing.assert_allclose(confidence, [float(r["msp"]) for r in rows], rtol=0, atol=1e-14)
    return {k: (p, m) for k, p, m in zip(keys, prediction, confidence)}


def saved_decisions(ids, labels):
    with gzip.open(RESULTS / "decisions.csv.gz", "rt", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [r["source_id"] for r in rows] != ids:
        raise ValueError("Published decisions and frozen test sources differ")
    np.testing.assert_array_equal(labels, [int(r["label"]) for r in rows])
    return (np.array([int(r["vertical_prediction"]) for r in rows]),
            np.array([int(r["square_prediction"]) for r in rows]),
            np.array([float(r["vertical_msp"]) for r in rows]),
            np.array([bool(int(r["request_square"])) for r in rows]),
            np.array([int(r["directed_prediction"]) for r in rows]))


def request_mask(confidence, tie_rank):
    boundary = np.partition(confidence, QUOTA - 1)[QUOTA - 1]
    requested = confidence < boundary
    tied = np.flatnonzero(confidence == boundary)
    ranked = np.argsort(tie_rank[tied], kind="stable")
    requested[tied[ranked[:QUOTA - requested.sum()]]] = True
    if requested.sum() != QUOTA:
        raise ValueError("Unexpected request count")
    return requested


def metrics(vertical, square, requested):
    delta = square.astype(np.int8) - vertical
    baseline = vertical.mean()
    gain = delta[requested].sum() / len(vertical)
    uniform_gain = 0.30 * delta.mean()
    return 100 * np.array([baseline, square.mean(), baseline + gain, baseline + uniform_gain,
                           gain, uniform_gain, gain - uniform_gain])


def bootstrap(confidence, vertical, square, scheme):
    rng = np.random.default_rng(SCHEMES[scheme])
    first = np.arange(900)[:, None] * 40
    draws = np.empty((2000, len(COLUMNS)))
    for i in range(len(draws)):
        if scheme == "within":
            ix = (first + rng.integers(40, size=(900, 40))).ravel()
        else:
            ix = (rng.integers(900, size=(900, 1)) * 40 + np.arange(40)).ravel()
        draws[i] = metrics(vertical[ix], square[ix], request_mask(confidence[ix], ix))
    return draws


def run(args):
    pins = json.loads((HERE / "provenance.json").read_text())
    records, ids, labels = load_cohort(pins)
    archived = json.loads((RESULTS / "comparison.json").read_text())
    verify_release = args.regenerated is None
    path = args.logits or args.regenerated
    vp, sp, msp, published_request, published_decision = saved_decisions(ids, labels)
    original = None
    if path is not None:
        scores = {c: load_scan(path / c, c, records, pins, verify_release)
                  for c in ("original", "vertical", "variant5")}
        original = sum(int(p == records[k][0]) for k, (p, _) in scores["original"].items())
        if abs(original / 500 - 52.42) > 1.0:
            raise ValueError(f"Original-condition verification failed: {original}/50000 correct")
        if verify_release and original != archived["original_screen"]["correct"]:
            raise ValueError("Original-condition accuracy differs from the released result")
        vertical = np.array([scores["vertical"][k][0] for k in ids])
        conf = np.array([scores["vertical"][k][1] for k in ids])
        square = np.array([scores["variant5"][k][0] for k in ids])
        if verify_release:
            np.testing.assert_array_equal(vertical, vp)
            np.testing.assert_array_equal(square, sp)
            np.testing.assert_allclose(conf, msp, atol=1e-14, rtol=0)
        vp, sp, msp = vertical, square, conf
    requested = request_mask(msp, np.arange(N_TEST))
    requested_ids = "".join(k + "\n" for k, used in zip(ids, requested) if used)
    mask_digest = hashlib.sha256(requested_ids.encode()).hexdigest()
    final = np.where(requested, sp, vp)
    if verify_release:
        np.testing.assert_array_equal(requested, published_request)
        np.testing.assert_array_equal(final, published_decision)
        if mask_digest != pins["request_id_file_sha256"]:
            raise ValueError("First-scan request list differs from the frozen list")
    v, s = vp == labels, sp == labels
    counts = {}
    for name, changes in (("corrections", s & ~v), ("losses", v & ~s)):
        counts[name] = {"directed": int((requested & changes).sum()),
                        "all_pairs": int(changes.sum()), "uniform_expected": 0.30 * int(changes.sum())}
        if verify_release:
            for k, count in counts[name].items():
                np.testing.assert_allclose(count, archived["counts"][name][k], atol=1e-12, rtol=0)
    stats = {name: {"estimate": float(value)} for name, value in zip(COLUMNS, metrics(v, s, requested))}
    output = args.output
    if output:
        output.mkdir(parents=True, exist_ok=True)
    for scheme in SCHEMES:
        draws = bootstrap(msp, v, s, scheme)
        if verify_release:
            expected = np.load(RESULTS / f"bootstrap_{scheme}.npy", allow_pickle=False)
            np.testing.assert_allclose(draws, expected, atol=2e-12, rtol=0)
        for j, name in enumerate(COLUMNS):
            stats[name][scheme + "_ci95"] = np.percentile(draws[:, j], [2.5, 97.5]).tolist()
        if output:
            np.save(output / f"bootstrap_{scheme}.npy", draws)
    if verify_release:
        for name, values in stats.items():
            for key, value in values.items():
                np.testing.assert_allclose(value, archived["stats"][name][key], atol=2e-12, rtol=0)
    report = {"n": N_TEST, "requests": QUOTA, "requested_ids_sha256": mask_digest,
              "counts": counts, "stats": stats, "bootstrap_columns": COLUMNS}
    if original is not None:
        report["original_correct_of_50000"] = original
    if output:
        (output / "requested_source_ids.txt").write_bytes(requested_ids.encode())
        (output / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--logits", type=Path, help="Directory containing the extracted release logit bundle")
    inputs.add_argument("--regenerated", type=Path, help="Directory containing newly inferred scores")
    parser.add_argument("--output", type=Path, help="Write reconstructed estimates, draws and requested IDs here")
    run(parser.parse_args())
