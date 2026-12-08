"""Verify the released EventCLIP policy decisions, counts, intervals and initial request list."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
ACTIONS = ("continue", "horizontal", "square")
RULES = ("replace", "average")


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_blocks():
    for stage in ("native", "original30k", "first", *ACTIONS):
        path = ROOT / "outputs" / stage
        receipt = read_json(path / "receipt.json")
        predictions = path / "predictions.csv"
        assert digest(predictions) == receipt["files"]["predictions.csv"]
        scored = read_rows(predictions)
        assert len({row["source_id"] for row in scored}) == len(scored) == receipt["count"]
        correct = sum(row["label"] == row["prediction"] for row in scored
                      if row["evaluated"].lower() in ("1", "true"))
        assert correct == receipt["correct"]
        archived = path / "logits.npy"
        if archived.is_file():
            assert digest(archived) == receipt["files"]["logits.npy"]
            logit = np.load(archived, mmap_mode="r")
            assert logit.shape == (len(scored), 1000)
            classes = np.array([int(row["prediction"]) for row in scored])
            labels = np.array([int(row["label"]) for row in scored])
            valid = np.array([row["evaluated"].lower() in ("1","true") for row in scored])
            from_logits = logit.argmax(axis=1)
            assert int(np.sum((from_logits == labels) & valid)) == receipt["logit_argmax_correct"]
            if stage == "native":
                assert int(np.sum(from_logits != classes)) == 3148
            else:
                np.testing.assert_array_equal(from_logits[valid], classes[valid])
        if stage == "native":
            assert correct == 26590 and receipt["logit_argmax_correct"] == 26524
        if stage == "original30k":
            assert correct == 22373 and receipt["logit_argmax_correct"] == correct


def main():
    verify_blocks()
    results = ROOT / "results"
    summary = read_json(results / "summary.json")
    records = read_rows(results / "decisions.csv.gz")
    n = len(records)
    assert n == summary["n"] == 36000
    y = np.array([int(row["label"]) for row in records])
    _, per_class = np.unique(y, return_counts=True)
    assert len(per_class) == 900 and np.all(per_class == 40)
    first = np.array([int(row["first_class"]) for row in records])
    gate = np.array([bool(int(row["requested"])) for row in records])
    ids = [row["source_id"] for row in records]
    assert len(set(ids)) == n and gate.sum() == summary["requests"] == 10800
    expected_order = sorted(range(n), key=lambda i: (float(records[i]["first_msp"]), ids[i]))
    ranked = [ids[i] for i in expected_order[:10800]]
    saved_list = ROOT / "requested_ids.txt"
    assert saved_list.read_text().splitlines() == ranked
    assert set(np.array(ids)[gate]) == set(ranked)
    assert digest(saved_list) == read_json(ROOT / "mask_receipt.json")["sha256"]
    first_correct = first == y
    assert int(first_correct.sum()) == summary["first_correct"]
    points = {}
    return_if_requested = {}
    for rule in RULES:
        for act in ACTIONS:
            prediction = np.array([int(row[f"{act}_{rule}_if_requested"]) for row in records])
            full = np.array([bool(int(row[f"{act}_complete"])) for row in records])
            np.testing.assert_array_equal(prediction[~full], first[~full])
            eligible_correct = y == prediction
            actual = np.where(gate, eligible_correct, first_correct)
            returned = summary["policies"][rule + "." + act]
            assert int(actual.sum()) == returned["correct"]
            assert int((~first_correct & actual).sum()) == returned["rescues"]
            assert int((first_correct & ~actual).sum()) == returned["losses"]
            assert int((full & gate).sum()) == returned["completed"]
            return_if_requested[rule,act] = eligible_correct.astype(int)
        for act in ("horizontal", "square"):
            change = return_if_requested[rule,act] - return_if_requested[rule,"continue"]
            directed = 100 * change[gate].sum() / n
            uniform = 100 * gate.mean() * change.mean()
            for allocation, value in (("directed",directed), ("uniform",uniform),
                                      ("directed_minus_uniform",directed-uniform)):
                points[f"{allocation}.{rule}.{act}_minus_continue"] = value
    points["directed.square_minus_continue.average_minus_replace"] = (
        points["directed.average.square_minus_continue"] - points["directed.replace.square_minus_continue"]
    )
    with np.load(results / "paired_draws.npz", allow_pickle=False) as draws:
        columns = draws["columns"].tolist()
        assert set(columns) == set(summary["metrics"]) == set(points)
        for i, metric in enumerate(columns):
            data = summary["metrics"][metric]
            np.testing.assert_allclose(data["estimate"], points[metric], atol=1e-12, rtol=0)
            for design in ("within_class", "whole_class"):
                sampled = draws[design]
                assert sampled.shape == (2000,len(columns))
                limits = np.percentile(sampled[:,i],[2.5,97.5])
                np.testing.assert_allclose(limits, data[design + "_95"], atol=1e-12, rtol=0)
    print("Verified six prediction tables, 10,800 requests, six terminal policies, and",
          len(points), "paired contrasts with both interval designs.")


if __name__ == "__main__":
    main()
