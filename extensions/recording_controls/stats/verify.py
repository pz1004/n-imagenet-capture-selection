"""Literal cohort and resampled-photograph checks against the compressed implementation."""

import hashlib
import json
import platform
import numpy as np
import pandas as pd
from analyze import ROOT, OUT, MODELS, BUDGETS, RULES, ACTIONS
from scipy.stats import norm


def ordered(df, ids):
    assert set(df.source_id) == set(ids)
    return df.set_index("source_id").loc[ids]


def main():
    value = pd.read_csv(OUT / "absolute.csv")
    dig = hashlib.sha256
    att = {}
    for k, model in MODELS.items():
        cal = np.load(
            ROOT / f"block_study/orientation/results/selector_inputs_{model}_policy.npz"
        )
        test = np.load(
            ROOT / f"block_study/orientation/results/selector_inputs_{model}_test.npz"
        )
        assert not (set(cal["ids"]) & set(test["ids"]))
        frames = {}
        for a in ("continue", *ACTIONS):
            frames[a] = ordered(
                pd.read_csv(
                    ROOT / f"calibrated_reference/results/{model}/{a}_decisions.csv.gz"
                ),
                test["ids"],
            )
        tv = ordered(
            pd.read_csv(ROOT / f"budget_starts/results/decisions_{k}.csv.gz"),
            test["ids"],
        )
        draws = np.load(OUT / f"cutoff_{k}.npz")
        rng = np.random.default_rng(2026113002)
        tested = [0, 1, 2, 17, 67, 113, 628, 1101, 1999]
        for i in range(2000):
            j = rng.integers(900, size=900)
            if i not in tested:
                continue
            ii = (j[:, None] * 5 + np.arange(5)[None, :]).ravel()
            tt = (j[:, None] * 40 + np.arange(40)[None, :]).ravel()
            rounded = np.sort(cal["msp"][ii])
            threshold = np.mean(rounded[1349:1351])
            use = test["msp"][tt] < threshold
            y = test["labels"][tt[use]]
            tt = tt[use]
            row = [
                threshold,
                (cal["msp"][ii] < threshold).sum(),
                len(tt),
                len(tt) / 360,
            ]
            for a in ACTIONS:
                rep = tv[f"vertical_{a}_replacement"].to_numpy()[tt] == y
                repc = tv.vertical_vertical_replacement.to_numpy()[tt] == y
                ave = frames[a]["average"].to_numpy()[tt] == y
                avec = frames["continue"]["average"].to_numpy()[tt] == y
                row.extend(
                    [(rep.sum() - repc.sum()) / 360, (ave.sum() - avec.sum()) / 360]
                )
            np.testing.assert_allclose(row, draws["draws"][i], atol=1e-9)
        for w in BUDGETS:
            t = pd.read_csv(
                ROOT / f"block_study/blocks/results/decisions_{w}_{k}.csv.gz"
            )
            first = t["first"].to_numpy()
            labels = t.label.to_numpy()
            mask = t.requested.to_numpy().astype(bool)
            for arm in ("continue", "square"):
                for rule in RULES:
                    z = t[arm + "_" + rule].to_numpy()
                    for allocation in ("directed", "random"):
                        target = value.query(
                            "model==@model and window==@w and allocation==@allocation and rule==@rule"
                        ).iloc[0]
                        expected = 100 * (
                            (np.where(mask, z, first) == labels).mean()
                            if allocation == "directed"
                            else (
                                0.7 * (first == labels).mean()
                                + 0.3 * (z == labels).mean()
                            )
                        )
                        assert abs(target[arm + "_pct"] - expected) < 1e-9
        att[model] = dict(cutoff_literal_draws=tested, absolute_cells_checked=32)
    allwidth = pd.read_csv(OUT / "label_widths.csv")
    proof = allwidth[allwidth.model != "EventCLIP"].copy()
    old = pd.read_csv(ROOT / "block_study/mechanism/results/label_budget.csv").rename(
        columns={"labeled_requests": "n_per_fit"}
    )
    merged = proof.merge(
        old, on=["model", "follow", "n_per_fit"], validate="one_to_one"
    )
    assert len(merged) == 24
    np.testing.assert_allclose(merged.actual_boot_error_width, merged.error_width)
    np.testing.assert_allclose(
        merged.actual_boot_forecast_width, merged.forecast_hi - merged.forecast_lo
    )
    np.testing.assert_allclose(
        allwidth.paired_error_sd**2,
        allwidth.forecast_sd**2 + allwidth.test_sd**2 - 2 * allwidth.forecast_test_cov,
    )
    b = np.load(ROOT / "block_study/orientation/results/selector_draws_R34-Hist.npz")
    names = b["names"].tolist()
    est = lambda a: (
        (
            a[..., names.index("correct_selector")]
            - np.maximum(
                a[..., names.index("correct_square")],
                a[..., names.index("correct_continuation")],
            )
        )
        / 360
    )
    full = est(b["point"])
    boot = est(b["draws"])
    bias = boot.mean() - full
    p = (np.count_nonzero(boot < full) + np.count_nonzero(boot == full) / 2) / len(boot)
    limits = np.quantile(boot, norm.cdf(norm.ppf([0.025, 0.975]) + 2 * norm.ppf(p)))
    s = pd.read_csv(OUT / "selector_bias.csv").iloc[0]
    np.testing.assert_allclose(
        [full, bias, *limits], [s.point, s.bootstrap_bias, s.bc_lo, s.bc_hi]
    )
    inputs = [
        ROOT / "block_study/mechanism/results/label_budget_draws.npz",
        ROOT / "block_study/orientation/results/selector_draws_R34-Hist.npz",
    ]
    data = {str(f.relative_to(ROOT)): dig(f.read_bytes()).hexdigest() for f in inputs}
    out = {
        f.name: dig(f.read_bytes()).hexdigest()
        for f in sorted(OUT.iterdir())
        if f.suffix in (".npz", ".csv")
    }
    (OUT / "verification.json").write_text(
        json.dumps(
            dict(
                python=platform.python_version(),
                numpy=np.__version__,
                inputs=data,
                outputs=out,
                checks=att,
                full_D9_widths=24,
                selector_counts_reconstruction=True,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        "Verified 96 absolute policy accuracies, 27 literal paired class draws, 24 historical forecast/error widths, 26 variance decompositions and the unrounded selector BC interval."
    )


if __name__ == "__main__":
    main()
