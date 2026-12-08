"""Independently check the crossed replay using weighted, source-sorted quotas."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DESIGNS = {
    "within_class": (2026113001, 2026113011),
    "whole_class": (2026113002, 2026113012),
}
N = 36000
K = 10800
C = np.arange(N).reshape(900, 40)


def get_rows(path):
    with gzip.open(path, "rt") as text:
        return list(csv.DictReader(text))


def exact_weight(w, order):
    ordered = w[order]
    position = np.searchsorted(np.cumsum(ordered), K, side="left")
    choice = ordered[: position + 1].copy()
    choice[-1] = K - choice[:-1].sum()
    return order[: position + 1], choice


def bootstrap_weights(rng, design, budget):
    if design == "whole_class":
        return np.repeat(np.bincount(rng.integers(900, size=900), minlength=900), 40)
    if budget:
        rng.integers(10, size=(900, 10))
    selected = np.take_along_axis(C, rng.integers(40, size=(900, 40)), axis=1)
    return np.bincount(selected.ravel(), minlength=N)


def parse_data(repo):
    ref = repo / "extensions/reference_continuation/results"
    scores = repo / "extensions/square_budgets/results"
    combined = np.ones(N, dtype=bool)
    reference = []
    for variant in ["prefix", "original_mask"]:
        records = get_rows(ref / (variant + "_decisions.csv.gz"))
        ids = [r["source_id"] for r in records]
        if variant == "prefix":
            aligned = ids
        assert aligned == ids
        ranks = sorted(range(N), key=lambda i: (float(records[i]["first_msp"]), i))
        effect = np.array(
            [
                (int(r["square_class_if_requested"]) == int(r["label"]))
                - (int(r["continue_class_if_requested"]) == int(r["label"]))
                for r in records
            ],
            dtype=int,
        )
        combined &= np.array(
            [
                r["square_complete"] == "1" and r["continue_complete"] == "1"
                for r in records
            ]
        )
        reference.append((np.asarray(ranks), effect))
    budget = []
    for model in ["histogram", "convnext"]:
        records = get_rows(scores / (model + "_test.csv.gz"))
        assert aligned == [r["source_id"] for r in records]
        gain = np.array(
            [
                (int(r["square_prediction"]) == int(r["label"]))
                - (int(r["vertical_prediction"]) == int(r["label"]))
                for r in records
            ],
            dtype=int,
        )
        rank = [
            np.array(sorted(range(N), key=lambda i: (float(records[i][k]), i)))
            for k in ["msp", "margin"]
        ]
        budget.append((gain, rank))
    return reference, combined, budget


def compute(ref, common, bud, weights, score_weights):
    results = []
    masks = [exact_weight(weights, order) for order, _ in ref]
    for restrict in [False, True]:
        size = weights[common].sum() if restrict else weights.sum()
        cells = []
        for ix, copies in masks:
            for _, effect in ref:
                values = copies * effect[ix]
                net = values[common[ix]].sum() if restrict else values.sum()
                cells.append(100 * int(net) / int(size))
        pp, ph, hp, hh = cells
        results += [*cells, ph - pp, hh - hp, hp - pp, hh - ph, hh - pp]
    margins = []
    for gain, orders in bud:
        nets = []
        for rule in orders:
            selected, copies = exact_weight(score_weights, rule)
            nets.append((gain[selected] * copies).sum())
        margins.append((nets[1] - nets[0]) / 360)
    return results, margins


def axis_outputs(repo, results):
    with (repo / "data/source_index.csv").open() as f:
        calibration = [
            r
            for r in csv.DictReader(f)
            if r["cohort"] == "full" and r["split"] == "calibration"
        ]
    calibration.sort(
        key=lambda r: (
            int(r["label"]),
            hashlib.sha256(("split/" + r["source_id"]).encode()).digest()[:8],
            r["source_id"],
        )
    )
    ids = [r["source_id"] for r in calibration[::10]]
    frozen = json.loads((results / "axis_check.json").read_text())
    assert (
        hashlib.sha256("".join(k + "\n" for k in ids).encode()).hexdigest()
        == frozen["calibration_sources_sha256"]
    )
    rows = get_rows(results / "calibration_axes.csv.gz")
    for axis, result in frozen["by_recording"].items():
        sample = [r for r in rows if r["known_recording"] == axis]
        assert [r["source_id"] for r in sample] == ids and len(ids) == 900
        counts = {}
        for r in sample:
            v = float(r["vertical_gain_fraction"])
            h = float(r["horizontal_gain_fraction"])
            guess = "vertical" if v >= h else "horizontal"
            if (
                int(r["duration_us"]) == 0
                or max(v, h) < 0.03
                or abs(v - h) < 0.15 * max(v, h)
            ):
                guess = "ambiguous"
            assert guess == r["estimate"]
            counts[guess] = counts.get(guess, 0) + 1
        assert counts == result["counts"]
        eligible = 900 - counts.get("ambiguous", 0)
        assert result["coverage"] == eligible / 900
        if axis != "square":
            assert result["agreement_given_decisive"] == counts[axis] / eligible
    known = [frozen["by_recording"][name] for name in ["vertical", "horizontal"]]
    passed = all(
        r["coverage"] >= 0.75 and r["agreement_given_decisive"] >= 0.8 for r in known
    )
    assert passed == frozen["known_axis_gate_passed"]
    assert ("square" in frozen["by_recording"]) == passed
    assert len(rows) == 900 * (2 + int(passed))
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()
    reference, common, budget = parse_data(args.repo)
    data = json.loads((args.results / "comparison.json").read_text())
    window_cols = data["window_draw_columns"]
    score_cols = data["margin_draw_columns"]
    sample = compute(reference, common, budget, np.ones(N, int), np.ones(N, int))
    for nums, cols, field in zip(
        sample, (window_cols, score_cols), ("window_contrasts", "margin_minus_msp")
    ):
        np.testing.assert_allclose(
            nums, [data[field][k]["estimate_pp"] for k in cols], rtol=0, atol=2e-13
        )
    for design, (seed, score_seed) in DESIGNS.items():
        a, b = np.random.default_rng(seed), np.random.default_rng(score_seed)
        full = np.load(
            args.results / ("windows_" + design + ".npy"), allow_pickle=False
        )
        margins = np.load(
            args.results / ("margins_" + design + ".npy"), allow_pickle=False
        )
        for i in range(2000):
            nums, ms = compute(
                reference,
                common,
                budget,
                bootstrap_weights(a, design, False),
                bootstrap_weights(b, design, True),
            )
            np.testing.assert_allclose(nums, full[i], rtol=0, atol=2e-13)
            np.testing.assert_allclose(ms, margins[i], rtol=0, atol=2e-13)
        for draws, cols, field in [
            (full, window_cols, "window_contrasts"),
            (margins, score_cols, "margin_minus_msp"),
        ]:
            endpoints = np.percentile(draws, [2.5, 97.5], axis=0).T
            np.testing.assert_allclose(
                endpoints, [data[field][k][design + "_ci95"] for k in cols]
            )
    counted = axis_outputs(args.repo, args.results)
    print(
        f"Independently verified all 4,000 draws for both diagnostics and {counted} calibration-axis records."
    )


if __name__ == "__main__":
    main()
