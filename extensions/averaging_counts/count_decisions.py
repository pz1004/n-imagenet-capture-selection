"""Attribute the accuracy change from averaging by first- and second-block correctness."""

import argparse
import csv
import gzip
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


MODELS = {"histogram": "R34-Hist", "convnext": "CNX-DiST", "eventclip": "EventCLIP"}
FOLLOW_UPS = {"vertical": "square", "horizontal": "vertical"}
N = 36_000
QUOTA = 10_800
CATEGORIES = ("error_kept", "correct_protected", "averaging_only_rescue", "averaging_only_loss")
METRICS = (
    "accuracy", "minus_continuation", "allocation_effect",
    "expected_random_accuracy", "expected_random_minus_continuation",
)


def read_rows(file):
    opener = gzip.open if file.suffix == ".gz" else open
    with opener(file, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def column(rows, field, dtype=int):
    return np.asarray([row[field] for row in rows], dtype=dtype)


def replay_classifier(model, rows, expected, results):
    photo = column(rows, "source_id", str)
    label = column(rows, "label")
    assert len(photo) == len(set(photo)) == N
    np.testing.assert_array_equal(label, np.repeat(np.arange(100, 1000), 40))
    traced = 0
    max_error = 0.
    for start, alternative in FOLLOW_UPS.items():
        first = column(rows, f"{start}_first_class")
        first_correct = first == label
        requested = column(rows, f"{start}_requested").astype(bool)
        score = column(rows, f"{start}_msp", float)
        # The original vertical replay uses archived row order to resolve CNN ties.
        ranking = (np.argsort(score, kind="stable") if start == "vertical" and model != "EventCLIP"
                   else np.lexsort((photo, score)))
        np.testing.assert_array_equal(np.sort(ranking[:QUOTA]), np.flatnonzero(requested))
        start_correct = int(first_correct.sum())
        accuracy = {}
        for follow in ("continue", alternative):
            field = f"{start}_{start if follow == 'continue' else follow}_"
            complete = column(rows, field + "complete").astype(bool)
            repl = column(rows, field + "replacement")
            avg = column(rows, field + "averaging")
            np.testing.assert_array_equal(repl[~complete], first[~complete])
            np.testing.assert_array_equal(avg[~complete], first[~complete])
            r = repl == label
            a = avg == label
            masks = (~first_correct & r & ~a, first_correct & ~r & a,
                     ~first_correct & ~r & a, first_correct & r & ~a)
            # Exactly one category applies whenever averaging and replacement
            # differ in correctness. Categories cannot overlap or include a fallback.
            np.testing.assert_array_equal(np.sum(masks, axis=0), (a != r) & complete)
            for design in ("directed", "random"):
                eligible = requested & complete if design == "directed" else complete
                weight = Fraction(1) if design == "directed" else Fraction(QUOTA, N)
                counts = [int(np.count_nonzero(mask & eligible)) for mask in masks]
                k, p, c, loss = counts
                totals = {}
                for rule, correct in (("replacement", r), ("averaging", a)):
                    gain = int(correct[eligible].sum()) - int(first_correct[eligible].sum())
                    totals[rule] = start_correct + weight * gain
                    accuracy[(design, follow, rule)] = totals[rule] * 100 / N
                assert totals["averaging"] - totals["replacement"] == weight * (p + c - k - loss)
                weighted = {name: float(weight * n) for name, n in zip(CATEGORIES, counts)}
                results.append({"model": model, "start": start, "follow": follow, "design": design,
                                "complete_requests": float(weight * int(eligible.sum())), **weighted,
                                "averaging_minus_replacement_points":
                                    float(weight * (p + c - k - loss) * 100 / N)})
        for follow in ("continue", alternative):
            for rule in ("replacement", "averaging"):
                directed = accuracy["directed", follow, rule]
                random = accuracy["random", follow, rule]
                dd = directed - accuracy["directed", "continue", rule]
                rd = random - accuracy["random", "continue", rule]
                for metric, val in zip(METRICS, (directed, dd, dd - rd, random, rd)):
                    ref = expected[model, start, follow, rule, metric]
                    err = abs(float(val) - ref)
                    assert err < 1e-12, (model, start, follow, rule, metric, float(val), ref)
                    max_error = max(max_error, err)
                    traced += 1
    return photo, label, traced, max_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="The budget_starts/results directory containing decisions and estimates.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    estimates = args.input / "estimates.csv"
    expected = {(r["model"], r["start"], r["follow"], r["rule"], r["metric"]): float(r["point"])
                for r in read_rows(estimates) if r["population"] == "all"}
    results = []
    hashes = {estimates.name: hashlib.sha256(estimates.read_bytes()).hexdigest()}
    keys = None
    total = 0
    error = 0.
    for slug, model in MODELS.items():
        path = args.input / f"decisions_{slug}.csv.gz"
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        photo, label, checks, largest = replay_classifier(model, read_rows(path), expected, results)
        if keys is None:
            keys = photo, label
        else:
            np.testing.assert_array_equal(photo, keys[0])
            np.testing.assert_array_equal(label, keys[1])
        total += checks
        error = max(error, largest)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "averaging_counts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    switch = {(r["model"], r["start"]): r for r in results
              if r["design"] == "random" and r["follow"] != "continue"}
    by_model = {}
    for model in ("R34-Hist", "CNX-DiST"):
        v, h = switch[model, "vertical"], switch[model, "horizontal"]
        by_model[model] = (v["correct_protected"] > v["error_kept"]
                           and h["error_kept"] > h["correct_protected"])
    report = {"source_photos": N, "requests": QUOTA, "classes": 900, "models": list(MODELS.values()),
              "input_sha256": hashes, "category_rows_reconciled_exactly": len(results),
              "archived_point_estimates_reconciled": total, "max_float_error_points": error,
              "random_switch_pattern_met_by_model": by_model,
              "random_switch_pattern_met_by_both_convolutional_models": all(by_model.values())}
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
