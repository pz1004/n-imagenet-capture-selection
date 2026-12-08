"""Reconstruct measured times and hypothetical switch-delay points from public tables."""
import argparse
import csv
import json
from pathlib import Path

def records(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))

def points(repo):
    root = repo / "extensions"
    costs = records(root / "block_study/mechanism/results/cost.csv")
    result = []
    for model in ("R34-Hist", "CNX-DiST", "EventCLIP"):
        eligible = {r["follow"]: r for r in costs if
                    (r["model"], r["start"], r["rule"]) == (model, "vertical", "averaging")}
        for action in ("stop", "continue", "horizontal", "square"):
            row = eligible["continue" if action == "stop" else action]
            accuracy = float(row["first_pct"])
            event_span = float(row["first_span_ms"])
            if action != "stop":
                accuracy += float(row["changed_minus_stop_pp"])
                event_span = float(row["follow_policy_ms"])
            delays = (0, 5, 10, 20) if action in ("horizontal", "square") else (0,)
            for delay in delays:
                result.append(dict(model=model, action=action, delay_ms=delay,
                                   time_ms=event_span + .3 * delay, accuracy_pct=accuracy))
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(points(args.repo), indent=2) + "\n")
