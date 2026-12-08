"""Replay the fixed-request, label-budget and individual-cutoff analyses. CPU only."""

from pathlib import Path
import os
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["NIMAGENET_REPLAY_REPO"]) / "extensions"
OUT = Path(os.environ["NIMAGENET_REPLAY_OUTPUT"])
OUT.mkdir(parents=True, exist_ok=True)
BLOCK = ROOT / "block_study"
BASE = BLOCK / "blocks/results"
ADAPT = ROOT / "reference_adaptation"
OLD = BLOCK / "mechanism/results"
SEL = BLOCK / "orientation/results"
NCLS, R, B, SEED = 900, 0.30, 2000, 2026113002
MODELS = {"histogram": "R34-Hist", "convnext": "CNX-DiST", "eventclip": "EventCLIP"}
BUDGETS = {
    "events30000": "30,000 events",
    "events60000": "60,000 events",
    "time11442": "11.442 ms",
    "time20000": "20 ms",
}
ACTIONS = ("horizontal", "square")
RULES = ("replacement", "averaging")


def ci(x):
    return np.quantile(x, [0.025, 0.975], axis=0)


def write_csv(name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")
    return df


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def classes(labels, each):
    np.testing.assert_array_equal(labels, np.repeat(np.arange(100, 1000), each))
    return np.asarray(labels, dtype=np.int16) - 100


def weights(n=B):
    rng = np.random.default_rng(SEED)
    return np.stack(
        [np.bincount(rng.integers(NCLS, size=NCLS), minlength=NCLS) for _ in range(n)]
    ).astype(np.int32)


def absolute():
    rows = []
    archive = read(BASE / "robustness.csv")
    for b, name in BUDGETS.items():
        for k, model in MODELS.items():
            t = read(BASE / f"decisions_{b}_{k}.csv.gz")
            classes(t.label, 40)
            assert t.source_id.is_unique and t.requested.sum() == 10800
            f = (t["first"] == t.label).to_numpy(dtype=np.int16)
            for alloc, w in (
                ("directed", t.requested.to_numpy()),
                ("random", np.full(len(t), R)),
            ):
                for rule in RULES:
                    row = dict(
                        window=b,
                        model=model,
                        allocation=alloc,
                        rule=rule,
                        stop_pct=100 * f.mean(),
                    )
                    for act in ("continue", "square"):
                        p = t[act + "_" + rule]
                        np.testing.assert_array_equal(
                            p[t[act + "_complete"] == 0],
                            t["first"][t[act + "_complete"] == 0],
                        )
                        correct = (p == t.label).to_numpy(dtype=np.int16)
                        row[act + "_pct"] = 100 * (f + w * (correct - f)).mean()
                        row[act + "_fallback_requests"] = float(
                            w @ (1 - t[act + "_complete"].to_numpy())
                        )
                    sub = archive[
                        (archive.model == k)
                        & (archive.rule == rule)
                        & (archive.allocation == alloc)
                        & (archive.window + archive.budget.astype(str) == b)
                    ].iloc[0]
                    np.testing.assert_allclose(
                        [row["square_pct"] - row["continue_pct"], row["stop_pct"]],
                        [sub.point_pp, sub.first_accuracy],
                        atol=1e-11,
                    )
                    row.update(
                        contrast_pp=sub.point_pp,
                        whole_lo=sub.whole_lo,
                        whole_hi=sub.whole_hi,
                    )
                    rows.append(row)
    return write_csv("absolute", rows)


def eventclip_policy():
    # Rank calibration sources independently within each class, as in the frozen split.
    table = read(ADAPT / "inputs/split_manifest.csv")
    table = table[table.split == "calibration"].copy()
    table["priority"] = table["source_id"].map(
        lambda key: hashlib.sha256(("split/" + key).encode()).digest()[:8]
    )
    table = table.sort_values(["label", "priority", "source_id"])
    assert len(table) == 9000 and table.source_id.is_unique
    chosen = table[table.groupby("label").cumcount() >= 5]
    ids, y = chosen.source_id.to_numpy(), chosen.label.to_numpy()
    classes(y, 5)
    base = ROOT / "calibrated_reference/eventclip_policy"
    decisions = {}
    for a in ("first", "continue", *ACTIONS):
        name = base / a / "predictions.csv"
        rec = json.loads((name.parent / "receipt.json").read_text())
        assert hashlib.sha256(name.read_bytes()).hexdigest() == rec["files"][name.name]
        t = read(name).set_index("source_id").loc[ids]
        np.testing.assert_array_equal(t.label, y)
        if a == "first":
            assert t.evaluated.all()
            first = t.prediction.to_numpy() == y
            msp = t.msp.to_numpy()
        else:
            decisions[a] = np.where(t.evaluated, t.prediction.to_numpy() == y, first)
    return pd.DataFrame(
        {
            "source_id": ids,
            "label": y,
            "first_msp": msp,
            **{
                a + "_if_requested_correct": v.astype(np.int8)
                for a, v in decisions.items()
            },
        }
    )


def load_cal():
    rec = read(ADAPT / "results/histogram/policy_decisions.csv.gz")
    states = {
        s: rec[rec.state == s].reset_index(drop=True)
        for s in ("released", *[f"seed{i}" for i in range(1, 6)])
    }
    states["convnext"] = read(ADAPT / "results/convnext/policy_decisions.csv.gz")
    states["eventclip"] = eventclip_policy()
    for d in states.values():
        classes(d.label, 5)
        np.testing.assert_array_equal(d.source_id, states["released"].source_id)
    return states


def test_inputs(k):
    t = read(ROOT / f"budget_starts/results/decisions_{k}.csv.gz")
    cls = classes(t.label, 40)
    d = np.column_stack(
        [
            (t[f"vertical_{a}_{rule}"] == t.label).to_numpy().astype(np.int8)
            - (t[f"vertical_vertical_{rule}"] == t.label).to_numpy()
            for a in ACTIONS
            for rule in RULES
        ]
    )
    return t, cls, d


def cutoff_forecast(states):
    rows = []
    tables = []
    clip_records = []
    class_draws = weights()
    for k, model in MODELS.items():
        t, ct, delta = test_inputs(k)
        p = states["released" if k == "histogram" else k]
        cp = classes(p.label, 5)
        assert set(t.source_id).isdisjoint(p.source_id)
        # Re-establish agreement with the calibrated source metadata before scoring.
        obs = np.load(SEL / f"selector_inputs_{model}_policy.npz", allow_pickle=False)
        np.testing.assert_array_equal(p.source_id, obs["ids"])
        np.testing.assert_allclose(p.first_msp, obs["msp"], rtol=2e-7, atol=1e-10)
        score_p = p.first_msp.to_numpy()
        score_t = t.vertical_msp.to_numpy()
        order = np.argsort(score_p, kind="stable")
        order_t = (
            np.lexsort((t.source_id.to_numpy(), score_t))
            if k == "eventclip"
            else np.argsort(score_t, kind="stable")
        )
        order_p = np.argsort(score_p, kind="stable")
        dcal = np.column_stack(
            [
                p[a + "_if_requested_correct"].to_numpy().astype(int)
                - p.continue_if_requested_correct
                for a in ACTIONS
            ]
        )
        ctr = np.empty((B + 1, 8))
        fc = np.empty((B + 1, 2, 4)) if k == "eventclip" else None
        for b, w in enumerate(
            np.vstack((np.ones((1, NCLS), dtype=np.int32), class_draws))
        ):
            cum = np.cumsum(w[cp[order]])
            ix = np.searchsorted(cum, [1350, 1351])
            boundary = score_p[order[ix]].mean()
            selected = score_t < boundary
            wp = w[ct[selected]]
            v = wp @ delta[selected]
            assert np.array_equal(np.floor(v), v)
            ctr[b] = [
                boundary,
                w[cp[score_p < boundary]].sum(),
                wp.sum(),
                wp.sum() / 360.0,
                *(v / 360.0),
            ]
            if fc is not None:

                def directed(order_, cls, data, quota):
                    ww = w[cls[order_]]
                    c = np.cumsum(ww)
                    j = np.searchsorted(c, quota)
                    take = ww[: j + 1].copy()
                    take[-1] -= c[j] - quota
                    return take @ data[order_[: j + 1]] * (100 / len(cls))

                fc[b, :, 0] = R * 100 / 4500 * (w[cp] @ dcal)
                fc[b, :, 1] = directed(order_p, cp, dcal, 1350)
                fc[b, :, 2] = directed(order_t, ct, delta[:, ::2], 10800)
                fc[b, :, 3] = R * 100 / 36000 * (w[ct] @ delta[:, ::2])
        labels = [
            "cutoff",
            "cal_request_n",
            "test_request_n",
            "test_request_pct",
            "horizontal_replacement",
            "horizontal_averaging",
            "square_replacement",
            "square_averaging",
        ]
        np.savez_compressed(
            OUT / f"cutoff_{k}.npz",
            names=labels,
            point=ctr[0],
            draws=ctr[1:],
            seed=SEED,
        )
        interval = ci(ctr[1:])
        for j, (arm, rule) in enumerate((a, r) for a in ACTIONS for r in RULES):
            rows.append(
                dict(
                    model=model,
                    follow=arm,
                    rule=rule,
                    cutoff=ctr[0, 0],
                    cal_n=int(ctr[0, 1]),
                    requested=int(ctr[0, 2]),
                    rate=ctr[0, 3],
                    rate_lo=interval[0, 3],
                    rate_hi=interval[1, 3],
                    contrast_pp=ctr[0, 4 + j],
                    whole_lo=interval[0, 4 + j],
                    whole_hi=interval[1, 4 + j],
                )
            )
        tables.append(
            dict(
                model=model,
                min_cal=int(ctr[1:, 1].min()),
                max_cal=int(ctr[1:, 1].max()),
                point_cal=int(ctr[0, 1]),
            )
        )
        if fc is not None:
            np.savez_compressed(
                OUT / "forecast_eventclip.npz",
                actions=ACTIONS,
                names=["random_cal", "directed_cal", "directed_test", "random_test"],
                point=fc[0],
                draws=fc[1:],
                seed=SEED,
            )
            for i, a in enumerate(ACTIONS):
                pt = fc[0, i]
                dl, dh = ci(fc[1:, i, 1] - fc[1:, i, 2])
                ref = read(BASE / "robustness.csv") if a == "square" else None
                if ref is not None:
                    ref = ref.query(
                        'model=="eventclip" and budget==30000 and allocation=="directed" and rule=="replacement"'
                    )
                    np.testing.assert_allclose(pt[2], ref.iloc[0].point_pp, atol=1e-10)
                clip_records.append(
                    dict(
                        model=model,
                        follow=a,
                        random_forecast=pt[0],
                        directed_forecast=pt[1],
                        test_directed=pt[2],
                        test_random=pt[3],
                        directed_error=pt[1] - pt[2],
                        error_lo=dl,
                        error_hi=dh,
                    )
                )
    write_csv("cutoff", rows)
    write_csv("cutoff_boundary_ties", tables)
    write_csv("forecast_eventclip", clip_records)


def selector():
    z = np.load(SEL / "selector_draws_R34-Hist.npz", allow_pickle=False)
    ix = z["names"].tolist().index("gain_over_stronger_pp")
    pt = z["point"][ix]
    x = z["draws"][:, ix]
    # Midrank definition accounts for the discrete one-correct-decision increments.
    p = (np.sum(x < pt) + 0.5 * np.sum(x == pt)) / len(x)
    z0 = norm.ppf(p)
    adj = norm.cdf(2 * z0 + norm.ppf([0.025, 0.975]))
    bc = np.quantile(x, adj)
    lo, hi = ci(x)
    return write_csv(
        "selector_bias",
        [
            dict(
                model="R34-Hist",
                point=pt,
                n_boot=len(x),
                bootstrap_mean=x.mean(),
                bootstrap_bias=x.mean() - pt,
                percentile_lo=lo,
                percentile_hi=hi,
                ties=int(np.sum(x == pt)),
                below=int(np.sum(x < pt)),
                z0=z0,
                tail_lo=adj[0],
                tail_hi=adj[1],
                bc_lo=bc[0],
                bc_hi=bc[1],
            )
        ],
    )


def label_budget(states):
    archive = np.load(OLD / "label_budget_draws.npz")
    f = archive["forecast"]
    e = archive["paired_error"]
    np.testing.assert_array_equal(archive["sizes"], [338, 675, 1013, 1350])
    ec = np.load(OUT / "forecast_eventclip.npz")
    pos = {"R34-Hist": 0, "Adapted R34-Hist": 1, "CNX-DiST": 2}
    groups = {
        "R34-Hist": ["released"],
        "Adapted R34-Hist": [f"seed{i}" for i in range(1, 6)],
        "CNX-DiST": ["convnext"],
        "EventCLIP": ["eventclip"],
    }
    rows = []
    widths = []
    details = []
    for model, group in groups.items():
        for ai, a in enumerate(ACTIONS):
            contribution = []
            requests = []
            for state in group:
                df = states[state]
                rank = np.argsort(df.first_msp.to_numpy(), kind="stable")
                mask = np.zeros(len(df), dtype=bool)
                mask[rank[:1350]] = True
                if "requested" in df:
                    np.testing.assert_array_equal(mask, df.requested)
                u = df[a + "_if_requested_correct"].to_numpy(
                    dtype=np.int16
                ) - df.continue_if_requested_correct.to_numpy(dtype=np.int16)
                assert np.isin(u, [-1, 0, 1]).all()
                details.append(
                    dict(
                        model=model,
                        state=state,
                        follow=a,
                        request_n=int(mask.sum()),
                        discordant=int((u[mask] != 0).sum()),
                        mu=u[mask].mean(),
                        q=np.mean(u[mask] ** 2),
                        forecast_pp=100 * np.mean(mask * u),
                    )
                )
                contribution.append(u * mask)
                requests.append(mask)
            union = np.any(requests, axis=0)
            v = np.mean(contribution, axis=0)
            q = np.mean(v[union] ** 2)
            mu = v[union].mean()
            a_rate = union.mean()
            coef_random = a_rate * (q - a_rate * mu**2)
            coef_select = a_rate**2 * (q - mu**2)
            np.testing.assert_allclose(coef_random, np.var(v), atol=1e-15)
            np.testing.assert_allclose(100 * a_rate * mu, 100 * np.mean(v))
            if model in pos:
                fc = f[:, pos[model], -1, ai]
                error = e[:, pos[model], -1, ai]
                truth = (
                    read(OLD / "forecast_main.csv")
                    .query("model==@model and follow==@a")
                    .iloc[0]
                )
                np.testing.assert_allclose(
                    v.mean() * 100, truth.directed_forecast, atol=1e-10
                )
            else:
                fc = ec["draws"][:, ai, 1]
                error = fc - ec["draws"][:, ai, 2]
                np.testing.assert_allclose(v.mean() * 100, ec["point"][ai, 1])
            iid_var_cal = coef_select / union.sum()
            deff = fc.var(ddof=1) / (1e4 * iid_var_cal)
            deff_random = fc.var(ddof=1) / (1e4 * coef_random / 4500)
            sizes = list(archive["sizes"]) if model in pos else [1350]
            # Label subsets in the existing sensitivity analysis use the same frozen priority across fits.
            pri = np.asarray(
                sorted(
                    range(4500),
                    key=lambda i: hashlib.sha256(
                        ("label-budget-v1/" + df.source_id.iat[i]).encode()
                    ).digest(),
                )
            )
            for ix, m in enumerate(sizes):
                picked = np.unique(
                    np.concatenate([pri[mask[pri]][:m] for mask in requests])
                )
                if model in pos:
                    fc0 = f[:, pos[model], ix, ai]
                    er0 = e[:, pos[model], ix, ai]
                else:
                    fc0, er0 = fc, error
                nominal = 3.92 * 100 * np.sqrt(coef_select / len(picked))
                widths.append(
                    dict(
                        model=model,
                        follow=a,
                        n_per_fit=m,
                        unique_labels=len(picked),
                        iid_forecast_full_width=nominal,
                        actual_boot_forecast_width=np.ptp(ci(fc0)),
                        actual_boot_error_width=np.ptp(ci(er0)),
                        design_effect=fc0.var(ddof=1)
                        / (10000 * coef_select / len(picked)),
                        forecast_sd=fc0.std(ddof=1),
                        paired_error_sd=er0.std(ddof=1),
                        test_sd=(fc0 - er0).std(ddof=1),
                        forecast_test_cov=np.cov(fc0, fc0 - er0)[0, 1],
                    )
                )
            for h in (0.25, 0.35, 0.50, 0.75):
                req = lambda v: int(np.ceil((1.96 / (h / 100)) ** 2 * v))
                rows.append(
                    dict(
                        model=model,
                        follow=a,
                        cal_n=4500,
                        request_n=int(union.sum()),
                        eligible_rate=a_rate,
                        q_or_joint_second_moment=q,
                        mu=mu,
                        forecast_pp=v.mean() * 100,
                        forecast_boot_variance=fc.var(ddof=1),
                        deff_request=deff,
                        deff_arrival=deff_random,
                        halfwidth=h,
                        request_labels_iid=req(coef_select),
                        request_labels_design=req(deff * coef_select),
                        screened_for_request_labels_design=int(
                            np.ceil(req(deff * coef_select) / a_rate)
                        ),
                        random_arrival_labels_iid=req(coef_random),
                        random_arrival_labels_design=req(deff_random * coef_random),
                    )
                )
    write_csv("label_budget", rows)
    write_csv("label_widths", widths)
    write_csv("per_state_moments", details)


def legacy_tests():
    result = []
    for family, path, h in (
        ("P1", "square_equivalence.csv", 6),
        ("P2", "allocation_reduction.csv", 3),
    ):
        t = read(ROOT / "budget_inference/results" / path)
        if family == "P1":
            t = t[t.margin == 1]
        assert len(t) == h
        for row in t.itertuples():
            count = int(round((B + 1) * row.p)) - 1
            np.testing.assert_allclose(row.p, (1 + count) / (B + 1), atol=1e-14)
            np.testing.assert_allclose(row.holm_p, h / (B + 1), atol=1e-14)
            result.append(
                dict(
                    family=family,
                    model=row.model,
                    rule=getattr(row, "rule", "paired reduction"),
                    n_draws=B,
                    raw_exceedances=count,
                    raw_plus_one=row.p,
                    holm_adjusted=row.holm_p,
                )
            )
    write_csv("mc_resolution", result)


if __name__ == "__main__":
    absolute()
    print("Absolute cells verified", flush=True)
    states = load_cal()
    cutoff_forecast(states)
    print("Cutoffs and retrospective forecast complete", flush=True)
    selector()
    label_budget(states)
    legacy_tests()
    print("Bias and label budget complete", flush=True)
