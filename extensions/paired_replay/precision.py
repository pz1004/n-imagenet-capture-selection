"""Compare the calibration planning rule with held-out precision for square replacement."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODELS = {"R34-Hist": "histogram", "CNX-DiST": "convnext", "EventCLIP": "eventclip"}
REQUEST_RATE = 0.30
Z95 = 1.96


def replay_draws(test, model, seed, n_draws):
    """Sample 900 whole classes and refill the fixed request quota in each draw."""
    ordered = test.sort_values(["msp", "source_id"] if model == "EventCLIP" else ["msp"],
                               kind="stable")
    classes, class_index = np.unique(ordered["label"], return_inverse=True)
    signed = ordered["square_minus_continue_replacement"].to_numpy(dtype=np.int64)
    quota = round(len(test) * REQUEST_RATE)
    np.testing.assert_array_equal(ordered["request_msp"].to_numpy(),
                                  np.arange(len(test)) < quota)
    rng = np.random.default_rng(seed)
    draws = np.zeros(n_draws)
    for i in range(n_draws):
        class_counts = np.bincount(rng.integers(len(classes), size=len(classes)),
                                   minlength=len(classes))
        weights = class_counts[class_index]
        cum = np.cumsum(weights)
        last = cum.searchsorted(quota)
        net = weights[:last + 1] @ signed[:last + 1] - (cum[last] - quota) * signed[last]
        draws[i] = 100 * net / len(test)
    return draws


def summarize(root):
    evidence = root / "paired-replay/evidence"
    planned = pd.read_csv(root / "revision-recording-controls/stats/results/label_budget.csv")
    forest = pd.read_csv(evidence / "forest_data.csv")
    with np.load(root / "revision-reference-fusion/inputs/policy_sources.npz") as sources:
        policy_ids = set(sources["source_id"])
        policy_classes, policy_sizes = np.unique(sources["label"], return_counts=True)
    assert len(policy_ids) == 4500 and len(policy_sizes) == 900 and (policy_sizes == 5).all()
    results = []
    for model, slug in MODELS.items():
        plan = planned.query("model == @model and follow == 'square' and halfwidth == 0.35").squeeze()
        assert plan.cal_n == len(policy_ids) and plan.request_n == 1350
        test = pd.read_csv(evidence / f"test_scores_{slug}.csv.gz", float_precision="round_trip")
        assert len(test) == 36000 and test["source_id"].is_unique
        assert policy_ids.isdisjoint(test["source_id"])
        test_classes, test_sizes = np.unique(test["label"], return_counts=True)
        np.testing.assert_array_equal(test_classes, policy_classes)
        assert (test_sizes == 40).all()
        requested = test["request_msp"].eq(1)
        m = int(requested.sum())
        assert m == 10800 and m / len(test) == REQUEST_RATE == plan.eligible_rate
        u = test.loc[requested, "square_minus_continue_replacement"].to_numpy()
        assert np.isin(u, [-1, 0, 1]).all()

        with np.load(evidence / f"score_draws_{slug}.npz") as archive:
            s, = np.flatnonzero(archive["scores"] == "MSP")
            k, = np.flatnonzero(archive["rules"] == "replacement")
            reference = archive["draws"][:, s, k]
            assert len(reference) == 2000
            np.testing.assert_allclose(archive["point"][s, k], 100 * REQUEST_RATE * u.mean())
            draws = replay_draws(test, model, int(archive["seed"]), len(reference))
        np.testing.assert_allclose(draws, reference, rtol=0, atol=1e-13)
        lower, upper = np.quantile(draws, [0.025, 0.975])
        panel = forest.query("panel == 'a' and model == @model and rule == 'replacement'").squeeze()
        np.testing.assert_allclose([lower, upper], [panel.lo, panel.hi], rtol=0, atol=1e-10)

        # Work in squared cohort percentage points. q is a correctness disagreement.
        cal_iid_coef = (100 * REQUEST_RATE) ** 2 * (plan.q_or_joint_second_moment - plan.mu ** 2)
        cal_coef = cal_iid_coef * plan.deff_request
        np.testing.assert_allclose(cal_coef / plan.request_n, plan.forecast_boot_variance, rtol=1e-10)
        assert np.ceil(Z95 ** 2 * cal_coef / plan.halfwidth ** 2) == plan.request_labels_design
        test_iid_var = (100 * REQUEST_RATE) ** 2 * u.var() / m
        result = dict(model=model, calibration_labels=int(plan.request_n),
                      projected_labels_for_035=int(plan.request_labels_design), test_labels=m,
                      projected_halfwidth_pp=Z95 * np.sqrt(cal_coef / m),
                      observed_percentile_halfwidth_pp=(upper - lower) / 2,
                      observed_normal_halfwidth_pp=Z95 * draws.std(ddof=1),
                      observed_lo_pp=lower, observed_hi_pp=upper,
                      calibration_design_effect=plan.deff_request,
                      test_design_effect=draws.var(ddof=1) / test_iid_var,
                      calibration_q=plan.q_or_joint_second_moment, test_q=np.mean(u ** 2))
        results.append(result)
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parents[1],
                        help="Project or extracted replay archive root")
    parser.add_argument("--output", type=Path, default=HERE / "precision.csv")
    args = parser.parse_args()
    table = summarize(args.root)
    table.to_csv(args.output, index=False, float_format="%.12g")
    print(table[["model", "projected_halfwidth_pp", "observed_percentile_halfwidth_pp",
                 "calibration_design_effect", "test_design_effect"]].to_string(index=False))
