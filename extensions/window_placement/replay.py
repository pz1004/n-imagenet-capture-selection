"""Reproduce the paired window-placement and exploratory score contrasts."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ("histogram", "convnext")
WINDOWS = ("prefix", "hash")
N, QUOTA, DRAWS = 36000, 10800, 2000
SAMPLE = np.arange(N)
DESIGNS = ("within_class", "whole_class")
WINDOW_KEYS = [
    "prefix_requests.prefix_outcomes",
    "prefix_requests.hash_outcomes",
    "hash_requests.prefix_outcomes",
    "hash_requests.hash_outcomes",
    "hash_minus_prefix_outcomes_on_prefix_requests",
    "hash_minus_prefix_outcomes_on_hash_requests",
    "hash_minus_prefix_requests_on_prefix_outcomes",
    "hash_minus_prefix_requests_on_hash_outcomes",
    "diagonal_change",
]
WINDOW_COLUMNS = [
    subset + "." + k for subset in ("all", "common_full") for k in WINDOW_KEYS
]
MARGIN_COLUMNS = [m + ".margin_minus_msp" for m in MODELS]


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def column(table, name, dtype):
    return np.array([r[name] for r in table], dtype=dtype)


def ranks(values):
    assert np.isfinite(values).all()
    return np.argsort(np.argsort(values, kind="stable"), kind="stable")


def select(rank, ix):
    # Duplicates of a source have the same effect at the quota boundary.
    return ix[np.argpartition(rank[ix], QUOTA - 1)[:QUOTA]]


def source_order(root):
    data = rows(root / "data/source_index.csv")
    cohort = [r for r in data if r["split"] == "test" and r["cohort"] == "full"]
    cohort.sort(
        key=lambda r: (
            int(r["label"]),
            hashlib.sha256(("split/" + r["source_id"]).encode()).digest()[:8],
            r["source_id"],
        )
    )
    ids = [r["source_id"] for r in cohort]
    labels = column(cohort, "label", int)
    assert len(set(ids)) == len(ids) == N
    np.testing.assert_array_equal(labels, np.repeat(np.arange(100, 1000), 40))
    return ids, labels


def load_data(root):
    receipt = json.loads((HERE / "provenance.json").read_text())
    assert sha(HERE / "PROTOCOL.md") == receipt["protocol_sha256"]
    for path, digest in receipt["inputs_sha256"].items():
        assert sha(root / path) == digest, path
    ids, y = source_order(root)
    refdir = root / "extensions/reference_continuation/results"
    scoredir = root / "extensions/square_budgets/results"
    order, effects = [], []
    common = np.ones(N, bool)
    for prefix in ("prefix", "original_mask"):
        table = rows(refdir / f"{prefix}_decisions.csv.gz")
        assert [r["source_id"] for r in table] == ids
        np.testing.assert_array_equal(column(table, "label", int), y)
        rank = ranks(column(table, "first_msp", float))
        req = rank < QUOTA
        np.testing.assert_array_equal(req, column(table, "request", int))
        first = column(table, "first_class", int)
        correct = {}
        for arm in ("continue", "square"):
            pred = column(table, arm + "_class_if_requested", int)
            valid = column(table, arm + "_complete", int).astype(bool)
            np.testing.assert_array_equal(
                column(table, arm + "_final_class", int), np.where(req, pred, first)
            )
            if prefix == "prefix" or arm == "continue":
                np.testing.assert_array_equal(pred[~valid], first[~valid])
            common &= valid
            correct[arm] = (pred == y).astype(int)
        order.append(rank)
        effects.append(correct["square"] - correct["continue"])
    assert np.sum((order[0] < QUOTA) & (order[1] < QUOTA)) == 6145
    models = {}
    for model in MODELS:
        table = rows(scoredir / f"{model}_test.csv.gz")
        assert [r["source_id"] for r in table] == ids
        np.testing.assert_array_equal(column(table, "label", int), y)
        first, second = (
            column(table, a + "_prediction", int) for a in ("vertical", "square")
        )
        gain = (second == y).astype(int) - (first == y)
        np.testing.assert_array_equal(gain, column(table, "gain", int))
        rank = {
            s: ranks(column(table, s, float) * (-1 if s == "entropy" else 1))
            for s in ("margin", "msp", "entropy")
        }
        models[model] = (gain, rank)
    return np.array(order), np.array(effects), common, models


def window_contrasts(cells):
    pp, ph, hp, hh = cells
    return [pp, ph, hp, hh, ph - pp, hh - hp, hp - pp, hh - ph, hh - pp]


def window_statistics(order, effects, common, ix):
    choices = [select(r, ix) for r in order]
    full = [[100 * int(d[pick].sum()) / len(ix) for d in effects] for pick in choices]
    size = int(common[ix].sum())
    restricted = [
        [100 * int(d[pick[common[pick]]].sum()) / size for d in effects]
        for pick in choices
    ]
    return window_contrasts(np.ravel(full)) + window_contrasts(np.ravel(restricted))


def score_statistics(models, ix):
    margin, entropy = [], []
    for name in MODELS:
        gain, rank = models[name]
        net = {s: int(gain[select(r, ix)].sum()) for s, r in rank.items()}
        margin.append(100 * (net["margin"] - net["msp"]) / len(ix))
        entropy.append(100 * (net["entropy"] - net["msp"]) / len(ix))
    return margin, entropy


def indices(rng, design, consume_calibration):
    if design == "whole_class":
        cls = rng.integers(900, size=(900, 1))
        return (cls * 40 + np.arange(40)).ravel()
    if consume_calibration:
        rng.integers(10, size=(900, 10))
    return (np.arange(900)[:, None] * 40 + rng.integers(40, size=(900, 40))).ravel()


def resample(root, design, order, effects, common, models):
    within = design == "within_class"
    rng_ref = np.random.default_rng(2026113001 if within else 2026113002)
    rng_scores = np.random.default_rng(2026113011 if within else 2026113012)
    window = np.empty((DRAWS, len(WINDOW_COLUMNS)))
    margin = np.empty((DRAWS, 2))
    entropy = np.empty((DRAWS, 2))
    for i in range(DRAWS):
        window[i] = window_statistics(
            order, effects, common, indices(rng_ref, design, False)
        )
        margin[i], entropy[i] = score_statistics(
            models, indices(rng_scores, design, True)
        )
    # Reproduce every original diagonal and both entropy controls under the original draws.
    refdir = root / "extensions/reference_continuation/results"
    old = json.loads((refdir / "comparison.json").read_text())
    for name, col in (("prefix", 0), ("original_mask", 3)):
        contrast = "all.directed.square_minus_continue"
        k = old[name]["draw_columns"].index(contrast)
        known = np.load(refdir / f"{name}_{design}.npy", allow_pickle=False)
        np.testing.assert_allclose(window[:, col], known[:, k], rtol=0, atol=1e-13)
    scoredir = root / "extensions/square_budgets/results"
    saved = np.load(
        scoredir / ("draws_within.npy" if within else "draws_whole_class.npy"),
        allow_pickle=False,
    )
    np.testing.assert_allclose(entropy, saved[:, [0, 2]], rtol=0, atol=1e-13)
    return window, margin


def quantiles(keys, point, within, whole):
    a, b = (np.percentile(draws, [2.5, 97.5], axis=0).T for draws in (within, whole))
    return {
        k: {
            "estimate_pp": float(p),
            "within_class_ci95": x.tolist(),
            "whole_class_ci95": y.tolist(),
        }
        for k, p, x, y in zip(keys, point, a, b)
    }


def make_results(root):
    order, effects, common, models = load_data(root)
    wc = window_statistics(order, effects, common, SAMPLE)
    mc, _ = score_statistics(models, SAMPLE)
    details, score_counts = {}, {}
    for cohort, eligible in (("all", np.ones(N, bool)), ("common_full", common)):
        bins = {}
        for mask, rank in zip(WINDOWS, order):
            used = (rank < QUOTA) & eligible
            for obs, d in zip(WINDOWS, effects):
                bins[mask + "_requests." + obs + "_outcomes"] = {
                    "requested": int(used.sum()),
                    "square_only_correct": int((used & (d > 0)).sum()),
                    "continue_only_correct": int((used & (d < 0)).sum()),
                }
        details[cohort] = {"n": int(eligible.sum()), "cells": bins}
    original = rows(root / "extensions/square_budgets/results/budget_curves.csv")
    for model, (gain, ranks_by_score) in models.items():
        score_counts[model] = {}
        for key, rank in ranks_by_score.items():
            pick = rank < QUOTA
            entry = {
                "requests": int(pick.sum()),
                "corrections": int(((gain > 0) & pick).sum()),
                "losses": int(((gain < 0) & pick).sum()),
            }
            saved = [
                r
                for r in original
                if r["model"] == model
                and r["policy"] == key
                and int(r["budget_pct"]) == 30
            ]
            assert len(saved) == 1
            assert all(float(saved[0][k]) == v for k, v in entry.items())
            score_counts[model][key] = entry
    draws = {
        name: resample(root, name, order, effects, common, models) for name in DESIGNS
    }
    wa, ma = draws["within_class"]
    wb, mb = draws["whole_class"]
    report = {
        "window_draw_columns": WINDOW_COLUMNS,
        "margin_draw_columns": MARGIN_COLUMNS,
        "draws_per_design": DRAWS,
        "requests": QUOTA,
        "shared_requests": 6145,
        "window_counts": details,
        "score_counts": score_counts,
        "window_contrasts": quantiles(WINDOW_COLUMNS, wc, wa, wb),
        "margin_minus_msp": quantiles(MARGIN_COLUMNS, mc, ma, mb),
    }
    arrays = {}
    for name, (windows, margins) in draws.items():
        arrays["windows_" + name] = windows
        arrays["margins_" + name] = margins
    return report, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=HERE.parents[1])
    parser.add_argument(
        "--write-to",
        type=Path,
        help="Write outputs to a separate directory instead of checking the archive",
    )
    args = parser.parse_args()
    report, arrays = make_results(args.repo)
    if args.write_to:
        args.write_to.mkdir(parents=True, exist_ok=True)
        for name, data in arrays.items():
            np.save(args.write_to / (name + ".npy"), data, allow_pickle=False)
        (args.write_to / "comparison.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    else:
        dest = HERE / "results"
        assert report == json.loads((dest / "comparison.json").read_text())
        for name, data in arrays.items():
            np.testing.assert_array_equal(
                data, np.load(dest / (name + ".npy"), allow_pickle=False)
            )
    print(
        "Verified paired window and margin comparisons and all four archived bootstrap controls."
    )


if __name__ == "__main__":
    main()
