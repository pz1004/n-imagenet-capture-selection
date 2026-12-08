"""Independently check curves, bootstrap counts and selected ridge fits."""

import json

import numpy as np
from replay import MODELS, OUT, ROOT, SEEDS, compact, rows


def verify_curves(table, data):
    gain = data["gain"]
    paid = int(np.count_nonzero(data["vertical"] == data["y"]))
    n = len(gain)
    bad = np.count_nonzero(gain < 0)
    good = np.count_nonzero(gain > 0)
    scores = data["scores"]
    order = {k: np.lexsort((np.arange(n), s if k in ("msp", "margin") else -s)) for k, s in scores.items()}
    for r in table:
        k = int(r["requests"])
        assert int(r["budget_pct"]) * n == 100 * k
        rule = r["policy"]
        if rule == "uniform":
            rescued, lost = good * (k / n), bad * (k / n)
        elif rule == "oracle":
            rescued, lost = min(k, good), max(k - (n - bad), 0)
        else:
            picks = order[rule][:k]
            rescued, lost = np.count_nonzero(gain[picks] > 0), np.count_nonzero(gain[picks] < 0)
        acc = 100 * (paid + rescued - lost) / n
        np.testing.assert_allclose(
            [rescued, lost, acc, 100 * (rescued - lost) / n],
            [float(r[c]) for c in ("corrections", "losses", "accuracy_pct", "gain_pp")],
            rtol=0,
            atol=3e-12,
        )
        upper = 100 * (paid + min(good, k) - max(k - (n - bad), 0)) / n
        assert acc <= upper + 1e-12
        if k in (0, n):
            np.testing.assert_allclose(
                acc, 100 * np.mean(data["vertical" if k == 0 else "square"] == data["y"])
            )


def standardize(train, val):
    center, scale = train.mean(axis=0), train.std(axis=0)
    z = (train - center) / scale
    zv = (val - center) / scale
    sqmean, sqstd = (z * z).mean(axis=0), (z * z).std(axis=0)
    return (np.column_stack([z, (z * z - sqmean) / sqstd]), np.column_stack([zv, (zv * zv - sqmean) / sqstd]))


def refit(cal, ix, testx, penalties):
    x, y = cal["x"][ix], cal["gain"][ix]
    cv = np.zeros(len(penalties))
    for f in range(5):
        retained = ix % 5 != f
        train, val = standardize(x[retained], x[~retained])
        mu = y[retained].mean()
        n = len(train)
        gram = train.T @ train / n
        target = train.T @ (y[retained] - mu) / n
        for j, lam in enumerate(penalties):
            slope = np.linalg.solve(gram + lam * np.eye(4), target)
            cv[j] += np.sum((y[~retained] - mu - val @ slope) ** 2)
    chosen = penalties[np.argmin(cv)]
    d, t = standardize(x, testx)
    beta = np.linalg.solve(d.T @ d + len(ix) * chosen * np.eye(4), d.T @ (y - y.mean()))
    return chosen, cv / len(ix), y.mean() + t @ beta


def weighted_sum(gain, order, weights):
    w = weights[order]
    total = np.cumsum(w)
    b = np.searchsorted(total, 10800, side="left")
    value = gain[order]
    return np.dot(w[:b], value[:b]) + (10800 - (total[b] - w[b])) * value[b]


def verify_draws(design, seed, cal, datasets, penalties):
    saved = np.load(OUT / f"draws_{design}.npy")
    fitted = np.load(OUT / f"ridge_fits_{design}.npy")
    rng = np.random.default_rng(seed)
    blocks_c = np.arange(9000).reshape(900, 10)
    blocks_t = np.arange(36000).reshape(900, 40)
    testx = datasets["histogram"]["x"].copy()
    testx[:, 1] -= 2.5
    basis = np.column_stack([np.ones(36000), testx, testx**2])
    static = {}
    for model, d in datasets.items():
        static[model] = {
            k: np.argsort(d["scores"][k] if k == "msp" else -d["scores"][k], kind="stable")
            for k in ("msp", "entropy")
        }
    for i, actual in enumerate(saved):
        if design == "within":
            ci = np.take_along_axis(blocks_c, rng.integers(10, size=blocks_c.shape), axis=1).ravel()
            ti = np.take_along_axis(blocks_t, rng.integers(40, size=blocks_t.shape), axis=1).ravel()
        else:
            classes = rng.integers(900, size=900)
            ci, ti = blocks_c[classes].ravel(), blocks_t[classes].ravel()
        w = np.bincount(ti, minlength=36000)
        output = []
        learned = basis @ fitted[i, 1:]
        if i % 40 == 0 or i == len(saved) - 1:
            lam, _, predictions = refit(cal, ci, datasets["histogram"]["x"], penalties)
            assert lam == fitted[i, 0]
            np.testing.assert_allclose(predictions, learned, rtol=0, atol=1e-11)
        for model, d in datasets.items():
            g = d["gain"]
            base = weighted_sum(g, static[model]["msp"], w)
            output.append(weighted_sum(g, static[model]["entropy"], w) - base)
            if model == "histogram":
                learned_order = np.argsort(-learned, kind="stable")
                output.append(weighted_sum(g, learned_order, w) - base)
        np.testing.assert_array_equal(actual, np.array(output) / 360)
    return np.percentile(saved, [2.5, 97.5], axis=0).T


def main():
    manifest = rows(ROOT / "data/source_index.csv")
    cal = compact("histogram", "calibration", manifest)
    inputs = {m: compact(m, "test", manifest) for m in MODELS}
    all_curves = rows(OUT / "budget_curves.csv")
    for m, d in inputs.items():
        verify_curves([r for r in all_curves if r["model"] == m], d)
    spec = json.loads((OUT / "calibration_fit.json").read_text())["frozen"]
    penalties = spec["penalties"]
    lam, cv, pred = refit(cal, np.arange(9000), inputs["histogram"]["x"], penalties)
    assert lam == spec["lambda"]
    np.testing.assert_allclose(cv, spec["fold_mean_squared_errors"], rtol=0, atol=2e-13)
    np.testing.assert_allclose(pred, inputs["histogram"]["scores"]["ridge"], rtol=0, atol=1e-11)
    facts = json.loads((OUT / "comparison.json").read_text())
    for design, seed in SEEDS.items():
        ci = verify_draws(design, seed, cal, inputs, penalties)
        for j, name in enumerate(facts["draw_columns"]):
            np.testing.assert_allclose(facts["contrasts"][name][design + "_ci95_pp"], ci[j], atol=1e-14)
    print("Confirmed all budget points and 4,000 paired samples, with 103 independent row-level ridge fits.")


if __name__ == "__main__":
    main()
