"""Recompute the chronological ConvNeXt-Base results and paired model contrasts."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


MODES = ("continue", "horizontal", "square")


def read_json(path):
    return json.loads(path.read_text())


def load_reference(repo):
    path = repo / "extensions/reference_continuation/replay.py"
    spec = importlib.util.spec_from_file_location("histogram_reference", path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    return ref


def load_decisions(ref, results, ids, labels, windows):
    tab = ref.rows(results / "prefix_decisions.csv.gz")
    assert [r["source_id"] for r in tab] == ids
    np.testing.assert_array_equal(ref.col(tab, "label", int), labels)
    vp = ref.col(tab, "first_class", int)
    msp = ref.col(tab, "first_msp", float)
    assert ((msp > 0) & (msp <= 1)).all()
    order = np.argsort(msp, kind="stable")
    request = np.zeros(len(ids), bool)
    request[order[:10800]] = True
    np.testing.assert_array_equal(request, ref.col(tab, "request", int))
    if windows:
        np.testing.assert_array_equal(vp, ref.col(windows["first"], "prediction", int))
        np.testing.assert_array_equal(msp, ref.col(windows["first"], "msp", float))
    valid, effective = {}, {}
    for mode in MODES:
        valid[mode] = ref.col(tab, mode + "_complete", int).astype(bool)
        p = ref.col(tab, mode + "_class_if_requested", int)
        assert ((p >= 0) & (p < 1000)).all()
        np.testing.assert_array_equal(p[~valid[mode]], vp[~valid[mode]])
        np.testing.assert_array_equal(np.where(request, p, vp), ref.col(tab, mode + "_final_class", int))
        if windows:
            w = windows[mode]
            np.testing.assert_array_equal(valid[mode], ref.col(w, "evaluated", int))
            np.testing.assert_array_equal(p, np.where(valid[mode], ref.col(w, "prediction", int), vp))
        effective[mode] = p
    common = np.logical_and.reduce(list(valid.values()))
    np.testing.assert_array_equal(common, ref.col(tab, "common_complete", int))
    return dict(ids=ids, y=labels, vp=vp, order=order, request=request, valid=valid, effective=effective, common=common)


def measure(indices, rank, effects, complete):
    selected = indices[np.argpartition(rank[indices], 10799)[:10800]]
    result = []
    for pool, requests in ((indices, selected), (indices[complete[indices]], selected[complete[selected]])):
        directed = 100 * effects[:, requests].sum(axis=1) / len(pool)
        uniform = 100 * effects[:, pool].sum(axis=1) * len(requests) / len(pool)**2
        result.extend([*directed, *uniform, *(directed - uniform)])
    return np.asarray(result)


def verify_intervals(draws, columns, stats, design):
    intervals = np.percentile(draws, [2.5, 97.5], axis=0)
    for j, key in enumerate(columns):
        np.testing.assert_allclose(intervals[:, j], stats[key][design + "_ci95"], rtol=0, atol=2e-13)


def replay(ref, results, report, cases, points_only):
    outputs = [report["prefix"], read_json(ref.OUT / "comparison.json")["prefix"]]
    columns = outputs[0]["draw_columns"]
    contrast = report["between_models"]
    delta_cols = contrast["draw_columns"]
    positions = [columns.index(k) for k in delta_cols]
    ranks, effects = [], []
    data = np.arange(36000)
    estimates = []
    for case, expected in zip(cases, outputs):
        names, matrix = ref.measures(case)
        assert columns == [s + "." + a + "." + k for s in ("all", "common_complete")
                           for a in ("directed", "uniform", "interaction") for k in names]
        assert expected["draw_columns"] == columns
        ranks.append(np.argsort(case["order"]))
        effects.append(matrix.T.astype(int))
        point = measure(data, ranks[-1], effects[-1], case["common"])
        estimates.append(point)
        np.testing.assert_allclose(point, [expected["stats"][k]["estimate"] for k in columns], rtol=0, atol=2e-13)
        assert ref.cases_summary(case) == expected["counts"]
    np.testing.assert_allclose((estimates[0]-estimates[1])[positions],
                               [contrast["stats"][k]["estimate"] for k in delta_cols], rtol=0, atol=2e-13)
    if points_only:
        return
    for design, seed in (("within_class", 2026113001), ("whole_class", 2026113002)):
        rng = np.random.default_rng(seed)
        targets = [np.load(folder / f"prefix_{design}.npy", allow_pickle=False) for folder in (results, ref.OUT)]
        delta = np.load(results / f"between_models_{design}.npy", allow_pickle=False)
        assert all(t.shape == (2000, len(columns)) for t in targets)
        assert delta.shape == (2000, len(delta_cols))
        for step in range(2000):
            if design == "within_class":
                draw = (np.arange(900)[:,None]*40 + rng.integers(40, size=(900,40))).ravel()
            else:
                draw = (rng.integers(900, size=(900,1))*40 + np.arange(40)).ravel()
            values = [measure(draw, r, m, c["common"]) for r, m, c in zip(ranks, effects, cases)]
            for observed, saved in zip(values, targets):
                np.testing.assert_allclose(observed, saved[step], rtol=0, atol=2e-13)
            np.testing.assert_allclose((values[0] - values[1])[positions], delta[step], rtol=0, atol=2e-13)
        verify_intervals(targets[0], columns, outputs[0]["stats"], design)
        verify_intervals(delta, delta_cols, contrast["stats"], design)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=here.parents[1], help="Study repository root")
    parser.add_argument("--results", type=Path, default=here/"results", help="ConvNeXt continuation result tables")
    parser.add_argument("--logits", type=Path, help="Extracted chronological ConvNeXt logit archive")
    parser.add_argument("--points-only", action="store_true", help="Verify endpoints without bootstrap replay")
    args = parser.parse_args()
    ref = load_reference(args.repo)
    ids, labels = ref.cohort()
    results = args.results
    report = read_json(results / "comparison.json")
    assert ref.digest(results.parent / "PROTOCOL.md") == report["protocol_sha256"]
    windows = {}
    if args.logits:
        for mode in ("first", *MODES):
            windows[mode] = ref.align(ref.verify_window(args.logits, mode), ids, labels)
    case = load_decisions(ref, results, ids, labels, windows)
    receipt = read_json(results.parent / "mask_receipt.json")
    frozen = "".join(ids[i] + "\n" for i in case["order"][:10800])
    assert hashlib.sha256(frozen.encode()).hexdigest() == receipt["sha256"]
    assert receipt["count"] == 10800 and receipt["n"] == 36000
    assert ref.paired_outcomes(case) == read_json(results / "paired_outcomes.json")
    old = ref.load_case("prefix", ids, labels, {})
    for mode in MODES:
        np.testing.assert_array_equal(case["valid"][mode], old["valid"][mode])
    assert int((case["request"] & old["request"]).sum()) == report["between_models"]["request_overlap"]
    replay(ref, results, report, (case, old), args.points_only)
    print("ConvNeXt square minus continuation, percentage points:", report["prefix"]["stats"]["all.directed.square_minus_continue"])
    print("Verified paired policies and point estimates." if args.points_only else
          "Verified both models, both request lists, and all 4,000 paired bootstrap draws and model differences.")


if __name__ == "__main__":
    main()
