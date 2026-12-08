"""Check the paired fusion, gradient and saccade comparisons from the replay archive."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def fusion(materials):
    evidence = materials / "paired-replay/evidence"
    models = {"histogram": "R34-Hist", "convnext": "ConvNeXt-DiST", "eventclip": "EventCLIP"}
    estimates = {}
    for key, name in models.items():
        scores = rows(evidence / f"test_scores_{key}.csv.gz")
        requested = [r for r in scores if int(r["request_msp"])]
        assert len({r["source_id"] for r in scores}) == len(scores) == 36000
        assert len(requested) == 10800
        with np.load(evidence / f"score_draws_{key}.npz") as saved:
            msp = saved["scores"].tolist().index("MSP")
            assert saved["rules"].tolist() == ["replacement", "averaging"]
            contrasts = saved["point"][msp]
            draws = saved["draws"][:, msp, :]
        assert draws.shape == (2000, 2)
        for col, rule in enumerate(("replacement", "averaging")):
            raw = np.array([int(r[f"square_minus_continue_{rule}"]) for r in requested])
            np.testing.assert_allclose(100 * raw.sum() / len(scores), contrasts[col])
        change = draws[:, 1] - draws[:, 0]
        estimates[name] = dict(replacement_points=contrasts[0], averaging_points=contrasts[1],
                               averaging_increment_points=contrasts[1] - contrasts[0],
                               paired_whole_class_interval_points=interval(change))
    contrasts = rows(materials / "paired-replay/fit-orientation/fit_contrasts.csv")
    released = [r for r in contrasts if r["state"] == "released" and r["comparator"] == "C"
                and r["model"] in models.values()]
    exceptions = [r for r in released if np.sign(float(r["replacement"])) != np.sign(float(r["averaging"]))]
    keys = ("model", "budget", "start", "action", "comparator")
    return dict(models=estimates, released_comparisons=len(released),
                same_sign=len(released) - len(exceptions),
                exceptions=[{k: r[k] for k in keys} for r in exceptions])


def saccades(materials):
    base = materials / "paired-replay/ncaltech"
    selected = [r for r in rows(base / "predictions.csv") if r["duration_ms"] == "25"]
    rank = sorted(selected, key=lambda r: (float(r["first_msp"]), r["source"]))
    k = round(0.30 * len(selected))
    requested = rank[:k]
    assert len({r["source"] for r in rank}) == len(selected) == 1742
    assert {r["source"] for r in requested} == {r["source"] for r in selected if int(r["quota_request"])}
    counts = np.array([[int(r[i + "_events"]) for i in ("continuation", "s3")] for r in requested])
    correct = np.array([[r[i + "_top1"] == r["true_class"] for i in ("continuation", "s3")] for r in requested])
    corrections = int(np.sum(correct[:, 1] & ~correct[:, 0]))
    losses = int(np.sum(correct[:, 0] & ~correct[:, 1]))
    point = 100 * (corrections - losses) / len(selected)
    quota = rows(base / "quota_reranked_intervals.csv")
    row, = [r for r in quota if (r["duration_ms"], r["saccade"], r["rule"]) == ("25", "s3", "replacement")]
    np.testing.assert_allclose(point, float(row["difference_points"]))
    # prepare.py places the next block at D and the third onset at 200 ms.
    duration_ms = 25
    continuation_end = 2 * duration_ms
    third_end = 200 + duration_ms
    return dict(test_photographs=len(selected), requests=k, additional_nominal_elapsed_ms=third_end - continuation_end,
                continuation_events_median=float(np.median(counts[:, 0])), third_events_median=float(np.median(counts[:, 1])),
                fewer_events_third=int(np.sum(counts[:, 1] < counts[:, 0])), corrections=corrections, losses=losses,
                replacement_points=point, whole_class_reranked_interval_points=[float(row[k]) for k in ("whole_rerank_l95", "whole_rerank_u95")],
                contrasts_including_zero=sum(float(r["whole_rerank_l95"]) <= 0 <= float(r["whole_rerank_u95"]) for r in quota),
                total_contrasts=len(quota))


def gradients(materials):
    base = materials / "paired-replay/fit-orientation"
    features = {r["source_id"]: r for r in rows(base / "rgb_anisotropy.csv.gz")}
    with np.load(materials / "revision-reference-fusion/inputs/policy_sources.npz") as src:
        calibration = src["source_id"]
    with np.load(base / "orientation_decisions.npz") as saved:
        test = saved["source_id"]
        rank = saved["convnext.30k.H.V.rank"]
        # Column zero contains replacement for the alternative minus continuation.
        outcomes = saved["convnext.30k.H.V.delta"][rank, 0]
        labels = saved["label"][rank] - 100
    assert len(rank) == len(test) == 36000 and len(calibration) == 4500 and set(test).isdisjoint(calibration)
    np.testing.assert_array_equal(np.bincount(labels), np.full(900, 40))
    tertiles = []
    for render in ("panel", "long640"):
        cuts = np.quantile([float(features[s][render]) for s in calibration], [1 / 3, 2 / 3])
        tertiles.append(np.digitize([float(features[s][render]) for s in test[rank]], cuts))
    groups = np.array(tertiles)
    quota = 10800

    def differences(indices):
        delta = outcomes[indices]
        strata = groups[:, indices]
        return [100 * (delta[g == 2].mean() - delta[g == 0].mean()) for g in strata]

    observed = differences(np.arange(quota))
    rng = np.random.default_rng(2026113002)
    samples = []
    ranked_ids = np.arange(len(rank))
    for _ in range(2000):
        repeats = np.bincount(rng.integers(900, size=900), minlength=900)
        sampled = np.repeat(ranked_ids, repeats[labels])[:quota]
        samples.append(differences(sampled))
    ci = np.quantile(samples, [0.025, 0.975], axis=0)
    ledger = rows(base / "orientation_tertiles.csv")
    result = {}
    for j, render in enumerate(("panel", "long640")):
        row, = [r for r in ledger if (r["render"], r["model"], r["budget"], r["start"], r["action"],
                                      r["rule"], r["tertile"]) == (render, "ConvNeXt-DiST", "30k", "H", "V", "replacement", "high_low")]
        np.testing.assert_allclose([observed[j], *ci[:, j]], [float(row[k]) for k in ("per100", "lo", "hi")])
        result[render] = dict(high_minus_low_per_100_requests=observed[j],
                              whole_class_reranked_interval=ci[:, j].tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("materials_root", type=Path, help="Extracted materials containing paired-replay/")
    args = parser.parse_args()
    result = dict(fusion=fusion(args.materials_root), ncaltech=saccades(args.materials_root),
                  cnx_horizontal_to_vertical_gradient=gradients(args.materials_root))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
