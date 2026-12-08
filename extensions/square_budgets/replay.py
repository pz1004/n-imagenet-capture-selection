"""Recompute the fixed-budget comparisons from the public per-source rows."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results"
MODELS = ("histogram", "convnext")
PENALTIES = np.array([0.1, 0.01, 0.001, 0.0001])
SEEDS = {"within": 2026113011, "whole_class": 2026113012}
CONTRASTS = ("histogram_entropy_minus_msp", "histogram_ridge_minus_msp", "convnext_entropy_minus_msp")


def rows(file):
    opener = gzip.open if file.suffix == ".gz" else open
    with opener(file, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def compact(model, split, manifest):
    table = rows(OUT / f"{model}_{split}.csv.gz")
    population = [
        (int(r["label"]), r["source_id"]) for r in manifest if r["cohort"] == "full" and r["split"] == split
    ]
    population.sort(key=lambda r: (r[0], hashlib.sha256(("split/" + r[1]).encode()).digest()[:8], r[1]))
    assert population == [(int(r["label"]), r["source_id"]) for r in table]
    ids = [r["source_id"] for r in table]
    y = np.array([int(r["label"]) for r in table])
    assert len(ids) == len(set(ids)) == {"test": 36000, "calibration": 9000}[split]
    np.testing.assert_array_equal(y, np.repeat(np.arange(100, 1000), len(y) // 900))
    v, s = (np.array([int(r[k + "_prediction"]) for r in table]) for k in ("vertical", "square"))
    gain = (s == y).astype(int) - (v == y)
    np.testing.assert_array_equal(gain, [int(r["gain"]) for r in table])
    scores = {
        k: np.array([float(r[k]) for r in table])
        for k in ("msp", "entropy", "margin", "ridge")
        if k in table[0]
    }
    duration = np.array([float(r["duration_ms"]) for r in table])
    x = scores["msp"]
    d = np.log1p(duration) - 2.5
    basis = np.column_stack([np.ones(len(y)), x, d, x * x, d * d])
    return dict(
        id=ids,
        y=y,
        vertical=v,
        square=s,
        gain=gain,
        scores=scores,
        duration=duration,
        x=np.column_stack([x, np.log1p(duration)]),
        basis=basis,
    )


def verify_logits(data, split, asset, model):
    from scipy.special import entr, softmax

    for condition, directory in (("vertical", "vertical"), ("square", "variant5")):
        path = (asset / split if model == "histogram" else asset) / directory
        source = rows(path / "predictions.csv")
        lookup = {r["source_id"]: i for i, r in enumerate(source) if r["split"] == split}
        assert len(lookup) == sum(r["split"] == split for r in source) == len(data["id"])
        ix = np.array([lookup[k] for k in data["id"]])
        np.testing.assert_array_equal(data["y"], [int(source[i]["label"]) for i in ix])
        z = np.load(path / "logits.npy", mmap_mode="r", allow_pickle=False)
        assert z.shape == (len(source), 1000) and z.dtype == np.float32
        for start in range(0, len(ix), 256):
            sl = slice(start, start + 256)
            batch = ix[sl]
            logits = z[batch].astype(np.float64)
            assert np.isfinite(logits).all()
            np.testing.assert_array_equal(logits.argmax(1), data[condition][sl])
            np.testing.assert_array_equal(logits.argmax(1), [int(source[i]["prediction"]) for i in batch])
            p = softmax(logits, axis=1)
            np.testing.assert_allclose(
                p.max(1), [float(source[i]["msp"]) for i in batch], rtol=2e-6, atol=1e-9
            )
            if condition == "vertical":
                top = np.sort(p, axis=1)[:, -2:]
                for name, values in (
                    ("msp", top[:, 1]),
                    ("margin", top[:, 1] - top[:, 0]),
                    ("entropy", entr(p).sum(1)),
                ):
                    np.testing.assert_allclose(values, data["scores"][name][sl], rtol=2e-11, atol=3e-14)
                duration = [
                    (int(source[i]["last_used_us"]) - int(source[i]["first_used_us"])) / 1000 for i in batch
                ]
                np.testing.assert_array_equal(duration, data["duration"][sl])


def ridge_stats(gram, penalties):
    """Fit standardized linear and quadratic features from weighted sufficient statistics."""
    size = gram[0, 0]
    moment = gram / size
    mu = moment[0, 1:3]
    var = np.diag(moment)[1:3] - mu * mu
    center = np.eye(5)
    center[0, 1:3] = -mu
    center[0, 3:5] = mu * mu - var
    center[1, 3], center[2, 4] = -2 * mu
    scale = np.sqrt(np.diag(center.T @ moment[:5, :5] @ center))
    design = center / scale
    cross = design.T @ moment[:5, :5] @ design
    target = design.T @ moment[:5, -1]
    penalized = cross[None, :, :] + penalties[:, None, None] * np.diag([0.0, 1, 1, 1, 1])
    standardized = np.linalg.solve(penalized, np.broadcast_to(target, (len(penalties), 5))[..., None])[
        :, :, 0
    ]
    return standardized @ design.T


def calibration_stats(data):
    joined = np.column_stack([data["basis"], data["gain"]])
    return (joined[:, :, None] * joined[:, None, :]).reshape(-1, 5, 6, 6)


def fit(stats, weights):
    # Source-hash rank modulo five is encoded in the second axis.
    by_fold = np.einsum("af,afij->fij", weights.reshape(-1, 5), stats)
    all_folds = by_fold.sum(axis=0)
    squared_error = np.zeros(len(PENALTIES))
    for validation in by_fold:
        betas = ridge_stats(all_folds - validation, PENALTIES)
        residual = np.column_stack([betas, -np.ones(len(PENALTIES))])
        squared_error += np.einsum("ki,ij,kj->k", residual, validation, residual)
    index = int(squared_error.argmin())
    beta = ridge_stats(all_folds, PENALTIES[index : index + 1])[0]
    return beta, index, squared_error / all_folds[0, 0]


def higher_scores(data, beta=None):
    s = data["scores"]
    ranks = {"msp": -s["msp"], "entropy": s["entropy"], "margin": -s["margin"]}
    if beta is not None:
        ranks["ridge"] = data["basis"] @ beta
    return ranks


def curves(model, data, ranks):
    n = len(data["y"])
    nfirst = np.count_nonzero(data["vertical"] == data["y"])
    signed = data["gain"]
    rows = []
    for name, score in dict(**ranks, oracle=signed, uniform=None).items():
        if name != "uniform":
            order = np.argsort(-score, kind="stable")
            rescue = np.r_[0, np.cumsum(signed[order] == 1)]
            loss = np.r_[0, np.cumsum(signed[order] == -1)]
        for pct in range(101):
            k = pct * n // 100
            if name == "uniform":
                good, bad = (np.count_nonzero(signed == sign) * k / n for sign in [1, -1])
            else:
                good, bad = int(rescue[k]), int(loss[k])
            rows.append(
                dict(
                    model=model,
                    policy=name,
                    budget_pct=pct,
                    requests=k,
                    accuracy_pct=(nfirst + good - bad) * 100 / n,
                    gain_pp=(good - bad) * 100 / n,
                    corrections=good,
                    losses=bad,
                )
            )
    return rows


def validate_masks(ids, per_model):
    indexed = {}
    files = {
        "histogram": ("extensions/variant5/results/histogram_decisions.csv.gz", "quota_req"),
        "convnext": ("extensions/convnext/results/decisions.csv.gz", "request_square"),
    }
    for model, (name, key) in files.items():
        with gzip.open(ROOT / name, "rt") as f:
            published = {r["source_id"] for r in csv.DictReader(f) if r[key] == "1"}
        mx = per_model[model]["scores"]["msp"]
        idx = np.argsort(mx, kind="stable")[:10800]
        assert {ids[i] for i in idx} == published and len(published) == 10800
        gain = per_model[model]["gain"][idx]
        counts = [int(np.count_nonzero(gain == s)) for s in (1, -1)]
        assert counts == {"histogram": [1379, 798], "convnext": [1514, 913]}[model]
        indexed[model] = {"mask_exactly_reproduced": True, "rescues_losses": counts}
    return indexed


def sum_requested(priority, gain, test_ix):
    k = 10800
    score = priority[test_ix]
    boundary = np.partition(score, -k)[-k]
    selected = score > boundary
    ties = np.flatnonzero(score == boundary)
    if len(ties) > 1:
        ties = ties[np.argsort(test_ix[ties], kind="stable")]
    selected[ties[: k - selected.sum()]] = True
    assert selected.sum() == k
    return int(gain[test_ix[selected]].sum())


def sample(rng, design):
    classes = np.arange(900)[:, None]
    if design == "within":
        train = classes * 10 + rng.integers(10, size=(900, 10))
        test = classes * 40 + rng.integers(40, size=(900, 40))
    else:
        drawn = rng.integers(900, size=(900, 1))
        train = drawn * 10 + np.arange(10)
        test = drawn * 40 + np.arange(40)
    return train.ravel(), test.ravel()


def bootstrap(design, stats, datasets):
    draws = np.empty((2000, len(CONTRASTS)))
    fits = np.empty((2000, 6))
    rng = np.random.default_rng(SEEDS[design])
    keys = {model: higher_scores(datasets[model]) for model in MODELS}
    for i in range(2000):
        train, test = sample(rng, design)
        beta, index, _ = fit(stats, np.bincount(train, minlength=9000))
        fits[i] = np.r_[PENALTIES[index], beta]
        differences = []
        for model in MODELS:
            data = datasets[model]
            signed = data["gain"]
            base = sum_requested(keys[model]["msp"], signed, test)
            differences.append(sum_requested(keys[model]["entropy"], signed, test) - base)
            if model == "histogram":
                differences.append(sum_requested(data["basis"] @ beta, signed, test) - base)
        draws[i] = np.array(differences) / 360
    np.testing.assert_array_equal(draws, np.load(OUT / f"draws_{design}.npy"))
    np.testing.assert_allclose(fits, np.load(OUT / f"ridge_fits_{design}.npy"), rtol=0, atol=1e-11)
    return np.percentile(draws, [2.5, 97.5], axis=0).T.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histogram-logits", type=Path, help="Extracted histogram-square-budget-logits.zip")
    parser.add_argument("--convnext-logits", type=Path, help="Extracted convnext-base-logits.zip")
    parser.add_argument("--points-only", action="store_true", help="Skip the two 2,000-draw bootstraps")
    args = parser.parse_args()
    facts = json.loads((OUT / "comparison.json").read_text())
    provenance = json.loads((HERE / "provenance.json").read_text())
    manifest_path = ROOT / "data/source_index.csv"
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == provenance["source_index_sha256"]
    assert hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest() == facts["protocol_sha256"]
    manifest = rows(manifest_path)
    cal = compact("histogram", "calibration", manifest)
    test = {m: compact(m, "test", manifest) for m in MODELS}
    if args.histogram_logits:
        verify_logits(cal, "calibration", args.histogram_logits, "histogram")
        verify_logits(test["histogram"], "test", args.histogram_logits, "histogram")
    if args.convnext_logits:
        verify_logits(test["convnext"], "test", args.convnext_logits, "convnext")

    spec = json.loads((OUT / "calibration_fit.json").read_text())["frozen"]
    stats = calibration_stats(cal)
    beta, ix, cv = fit(stats, np.ones(len(cal["y"])))
    assert PENALTIES[ix] == spec["lambda"]
    np.testing.assert_allclose(cv, spec["fold_mean_squared_errors"], rtol=0, atol=2e-13)
    np.testing.assert_allclose(beta, spec["beta"], rtol=0, atol=1e-11)
    for dataset in [cal, test["histogram"]]:
        np.testing.assert_allclose(dataset["basis"] @ beta, dataset["scores"]["ridge"], rtol=0, atol=1e-11)
    indexed = validate_masks(test["histogram"]["id"], test)
    assert indexed == facts["checks"]
    curves_by_model = []
    for m in MODELS:
        curves_by_model.extend(curves(m, test[m], higher_scores(test[m], beta if m == "histogram" else None)))
    expected = rows(OUT / "budget_curves.csv")
    assert len(expected) == len(curves_by_model) == 1111
    focal = []
    for actual, saved in zip(curves_by_model, expected):
        for key, value in actual.items():
            if isinstance(value, str):
                assert value == saved[key]
            else:
                np.testing.assert_allclose(value, float(saved[key]), atol=2e-12, rtol=0)
        if actual["budget_pct"] == 30:
            focal.append(actual)
    assert focal == facts["at_30_percent"]
    for name in CONTRASTS:
        model, rule = name.split("_")[:2]
        acc = {r["policy"]: r["accuracy_pct"] for r in focal if r["model"] == model}
        np.testing.assert_allclose(acc[rule] - acc["msp"], facts["contrasts"][name]["estimate_pp"])
    if not args.points_only:
        for design in SEEDS:
            limits = bootstrap(design, stats, test)
            for name, ci in zip(CONTRASTS, limits):
                np.testing.assert_allclose(
                    ci, facts["contrasts"][name][design + "_ci95_pp"], rtol=0, atol=1e-14
                )
    print(json.dumps(facts["contrasts"], indent=2))
    print(
        "Verified 1,111 points and both original request masks."
        if args.points_only
        else "Verified 1,111 points, both original request masks, 4,000 ridge refits and all paired draws."
    )


if __name__ == "__main__":
    main()
