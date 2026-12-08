"""Rebuild cohort accuracy, corrections and losses from the released fusion decisions."""
import argparse
import csv
import gzip
import json
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

MODELS = ("R34-Hist", "CNX-DiST", "EventCLIP")
ACTIONS = ("continue", "horizontal", "square")
RULES = {"average": "Averaging", "stack": "Stacking", "product": "Product"}


def summarize(results):
    accuracies, coefficients = [], []
    cohort = None
    for model in MODELS:
        first_policy = None
        for action in ACTIONS:
            source = results / model
            summary = json.loads((source / f"{action}_summary.json").read_text())
            with gzip.open(source / f"{action}_decisions.csv.gz", "rt", newline="") as handle:
                decisions = list(csv.DictReader(handle))
            keys = [(r["source_id"], int(r["label"])) for r in decisions]
            n = len(keys)
            if (n != 36000 or len({key for key, _ in keys}) != n or
                    sorted(Counter(y for _, y in keys).values()) != [40] * 900):
                raise ValueError(f"Unexpected photograph set in {source.name}/{action}")
            if cohort is None:
                cohort = keys
            if keys != cohort:
                raise ValueError("Photograph identities or labels differ between conditions")
            policy = [(int(r["first"]), int(r["requested"])) for r in decisions]
            if first_policy is None:
                first_policy = policy
            if policy != first_policy or sum(g for _, g in policy) != 10800:
                raise ValueError(f"Inconsistent request list for {model}/{action}")
            first_correct = sum(first == label for (first, _), (_, label) in zip(policy, keys))
            complete = [int(r["complete"]) for r in decisions]
            if sum(c * g for c, (_, g) in zip(complete, policy)) != summary["complete_test"]:
                raise ValueError(f"Inconsistent completed-request count for {model}/{action}")
            for rule, name in RULES.items():
                correct = rescues = losses = 0
                for row, (_, label), (first, requested), available in zip(decisions, keys, policy, complete):
                    conditional = int(row[rule])
                    if not available and conditional != first:
                        raise ValueError("Incomplete follow-up changed the predicted class")
                    final = conditional if available and requested else first
                    correct += final == label
                    rescues += first != label and final == label
                    losses += first == label and final != label
                expected = summary["rules"][rule]
                if (correct != first_correct + rescues - losses or
                        (correct, rescues, losses) != tuple(expected[k] for k in ("correct", "rescues", "losses"))):
                    raise ValueError(f"Counts disagree for {model}/{action}/{rule}")
                percent = (Decimal(correct) * 100 / n).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                accuracies.append(dict(model=model, action=action, rule=name, first_correct=first_correct,
                                       correct=correct, n=n, accuracy_pct=percent, corrections=rescues, losses=losses))
            first_log, followup_log, minimum_log = summary["params"][:3]
            coefficients.append(dict(model=model, action=action, n_cal_complete=summary["complete_policy"],
                                     log_p_first=first_log, log_p_second=followup_log, min_log_p=minimum_log))
    return accuracies, coefficients


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=here / "results")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    accuracy, stacking = summarize(args.results)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "cohort_accuracy.csv", accuracy)
    write_csv(args.output / "stacking_coefficients.csv", stacking)
