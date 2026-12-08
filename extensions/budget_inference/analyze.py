"""Replay exact request quotas and test the retrospective 30% contrast families."""
import argparse
import csv
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CNN = HERE.parent / "reference_fusion/results"
CLIP = HERE.parent / "strong_reference"
STATES = ("R34-Hist", "CNX-DiST", "EventCLIP")
RULES = ("replacement", "averaging")
ALLOC = ("directed", "random")
ACTIONS = ("continue", "horizontal", "square")
DESIGNS = ("within_class", "whole_class")
SOURCE = (CNN / "decisions_released.csv.gz", CNN / "decisions_convnext.csv.gz", CLIP / "results/decisions.csv.gz")
N = 36000
BUDGET = np.arange(101) * 360
RATE = np.arange(101) / 100
B = 2000
DEST = HERE / "results"


def configure(input_root, output):
    global CNN, CLIP, SOURCE, DEST
    input_root = HERE.parent if input_root is None else Path(input_root).resolve()
    if (input_root / "extensions").is_dir():
        input_root = input_root / "extensions"
    CNN = input_root / "reference_fusion/results"
    CLIP = input_root / "strong_reference"
    SOURCE = (CNN / "decisions_released.csv.gz", CNN / "decisions_convnext.csv.gz", CLIP / "results/decisions.csv.gz")
    DEST = output.resolve()


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def column(rows, key, dtype):
    return np.asarray([r[key] for r in rows], dtype=dtype)


def write_csv(path, records):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def durations(ids):
    meta = []
    for action in ("first", *ACTIONS):
        data = read(CLIP / "outputs" / action / "predictions.csv")
        ordered = {r["source_id"]: r for r in data}
        assert len(ordered) == N and set(ordered) == set(ids)
        rows = [ordered[k] for k in ids]
        start, stop = (column(rows, k, np.int64) for k in ("start", "stop"))
        first, last = (column(rows, k, np.int64) for k in ("first_us", "last_us"))
        assert np.all(last >= first)
        assert np.all((first == -1) == (start == stop))
        if action != "first":
            complete = column(rows, "evaluated", np.int32)
            np.testing.assert_array_equal(complete, (stop - start) == 30000)
        meta.append((first, last))
    first_start, first_end = meta[0]
    assert np.all(first_start >= 0)
    continue_start, continue_end = meta[1]
    assert np.all(continue_start[continue_start >= 0] >= first_end[continue_start >= 0])
    first_ms = (first_end - first_start) / 1000
    extra_ms = [np.where(continue_end >= 0, continue_end - first_end, 0) / 1000]
    for a, b in meta[2:]:
        extra_ms.append((b - a) / 1000)
    return first_ms.mean(), np.asarray(extra_ms)


class Decisions:
    def __init__(self, i):
        self.i = i
        rows = read(SOURCE[i])
        ids = column(rows, "source_id", str)
        assert len(set(ids)) == N
        self.ids = ids
        labels = column(rows, "label", int)
        np.testing.assert_array_equal(labels, np.repeat(np.arange(100, 1000), 40))
        first_class = column(rows, "first_class", int)
        s = column(rows, "first_msp", float)
        assert np.all(np.isfinite(s))
        self.order = np.lexsort((ids, s)) if i == 2 else np.argsort(s, kind="stable")
        mask = np.zeros(N, bool)
        mask[self.order[:10800]] = True
        np.testing.assert_array_equal(mask, column(rows, "requested" if i == 2 else "request", int))
        self.first = first_class == labels
        self.choice = np.empty((2, 3, N), dtype=bool)
        for k, action in enumerate(ACTIONS):
            complete = column(rows, action + "_complete", int).astype(bool)
            for j, rule in enumerate(RULES):
                if i == 2:
                    field = f"{action}_{('replace', 'average')[j]}_if_requested"
                else:
                    field = f"{action}_{('replacement', 'average')[j]}"
                pred = column(rows, field, int)
                np.testing.assert_array_equal(pred[~complete], first_class[~complete])
                self.choice[j, k] = pred == labels
        # rule x changed path (horizontal, square) x confidence-sorted photograph
        gains = self.choice[:, 1:].astype(np.int8) - self.choice[:, :1]
        self.diff_sorted = np.ascontiguousarray(gains.reshape(4, N)[:, self.order])

    def evaluate(self, weights):
        w = weights[self.order]
        end = np.cumsum(w, dtype=np.int32)
        ix = np.searchsorted(end, BUDGET, side="left")
        assert ix[-1] < N and end[-1] == N
        run = np.cumsum(self.diff_sorted * w, axis=1, dtype=np.int32)
        directed = run[:, ix] - (end[ix] - BUDGET) * self.diff_sorted[:, ix]
        random = run[:, -1, None] * RATE
        curves = np.stack((directed, random), axis=1).reshape(2, 2, 2, 101).transpose(0, 2, 1, 3)
        np.testing.assert_array_equal(curves[:, 0, :, -1], curves[:, 1, :, -1])
        return curves * (100. / N)


def replicate_weights(design, rng):
    if design == "whole_class":
        return np.repeat(np.bincount(rng.integers(900, size=900), minlength=900), 40).astype(np.int32)
    sampled = (40 * np.arange(900)[:, None] + rng.integers(40, size=(900, 40))).ravel()
    return np.bincount(sampled, minlength=N).astype(np.int32)


def prior_30(i, design):
    if i != 2:
        index = (0, 6)[i]
        axes = json.loads((CNN / "axes.json").read_text())
        assert axes["state"][index] == ("released", "convnext")[i]
        all_states = np.load(CNN / f"{design}.npy", mmap_mode="r")
        array = all_states[index] if design == "point" else all_states[:, index]
        return array[..., :2, :2, 3:]
    summary = json.loads((CLIP / "results/summary.json").read_text())["metrics"]
    archive = np.load(CLIP / "results/paired_draws.npz")
    names = list(archive["columns"])
    rows = []
    for rule in ("replace", "average"):
        al = []
        for alloc in ("directed", "uniform"):
            values = []
            for f in ACTIONS[1:]:
                col = f"{alloc}.{rule}.{f}_minus_continue"
                values.append(summary[col]["estimate"] if design == "point" else archive[design][:, names.index(col)])
            al.append(np.stack(values, axis=-1))
        rows.append(np.stack(al, axis=-2))
    return np.stack(rows, axis=-3)


def one_model(i):
    data = Decisions(i)
    first_ms, extra_ms = durations(data.ids)
    timing = []
    mechanism = []
    sample = data.order[:10800]
    for k, path in enumerate(ACTIONS):
        x = extra_ms[k]
        direct = np.r_[0., np.cumsum(x[data.order])[BUDGET[1:] - 1]] / N
        for a, adds in zip(ALLOC, (direct, RATE * x.mean())):
            for p in range(101):
                for delay in ((0,) if k == 0 else (0, 5, 10, 20)):
                    total = first_ms + adds[p] + RATE[p] * delay
                    timing.append(dict(model=STATES[i], path=path, allocation=a, budget=p,
                                       extra_delay_ms=delay, first_span_ms=first_ms, added_span_ms=adds[p], total_ms=total))
    for j, rule in enumerate(RULES):
        for k, path in enumerate(ACTIONS):
            corrected = ~data.first & data.choice[j, k]
            lost = data.first & ~data.choice[j, k]
            for a in ALLOC:
                if a == "directed":
                    corrections, losses = int(corrected[sample].sum()), int(lost[sample].sum())
                else:
                    corrections, losses = corrected.sum() * .3, lost.sum() * .3
                acc = (data.first.sum() + corrections - losses) * 100 / N
                mechanism.append(dict(model=STATES[i], rule=rule, path=path, allocation=a,
                                      corrections=corrections, losses=losses, accuracy=acc,
                                      first_accuracy=data.first.mean() * 100))
    p = data.evaluate(np.ones(N, np.int32))
    verified = {}
    sets = {"point": p}
    for j, des in enumerate(DESIGNS):
        rng = np.random.default_rng(2026113001 + j)
        arr = np.empty((B, *p.shape))
        for b in range(B):
            arr[b] = data.evaluate(replicate_weights(des, rng))
        sets[des] = arr
    for name, arr in sets.items():
        prior = prior_30(i, name)
        verified[name] = float(np.max(np.abs(arr[..., 30] - prior)))
        np.testing.assert_allclose(arr[..., 30], prior, rtol=0, atol=3e-12)
        np.testing.assert_array_equal(arr[..., 0], 0.)
        np.testing.assert_array_equal(arr[..., 0, :, 100], arr[..., 1, :, 100])
    np.savez_compressed(DEST / f"{STATES[i]}_curves.npz", **sets)
    return timing, mechanism, verified


def holm(p):
    p = np.asarray(p)
    ix = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p))
    adjusted[ix] = np.minimum(1., np.maximum.accumulate((len(p) - np.arange(len(p))) * p[ix]))
    return adjusted


def monte_p(error, threshold, side):
    if side == "absolute":
        lhs, rhs = np.abs(error), abs(threshold)
    elif side == "lower":
        lhs, rhs = error, threshold
    elif side == "upper":
        lhs, rhs = -error, -threshold
    else:
        raise ValueError(side)
    return (1 + (np.round(lhs, 10) >= np.round(rhs, 10)).sum()) / (1 + len(error))


def summarize():
    values, family1, family2 = [], [], []
    for i, model in enumerate(STATES):
        with np.load(DEST / f"{model}_curves.npz") as data:
            p, within, whole = (data[d] for d in ("point", *DESIGNS))
        interval = np.percentile(whole, (2.5, 97.5), axis=0)
        within_ci = np.percentile(within, (2.5, 97.5), axis=0)
        for j, rule in enumerate(RULES):
            for a, alloc in enumerate(ALLOC):
                for k, path in enumerate(ACTIONS[1:]):
                    for b in range(101):
                        coords = (j, a, k, b)
                        values.append(dict(model=model, rule=rule, allocation=alloc, path=path,
                                           budget=b, value=p[coords], whole_lo=interval[0][coords], whole_hi=interval[1][coords],
                                           within_lo=within_ci[0][coords], within_hi=within_ci[1][coords]))
            c = (j, 0, 1, 30)
            theta = p[c]
            error = whole[(slice(None), *c)] - theta
            for margin in (1., .7):
                lower = monte_p(error, theta + margin, "lower")
                upper = monte_p(error, theta - margin, "upper")
                lo, hi = interval[(slice(None), *c)]
                wlo, whi = within_ci[(slice(None), *c)]
                family1.append(dict(model=model, rule=rule, estimate=theta, whole_lo=lo, whole_hi=hi,
                                    within_lo=wlo, within_hi=whi, ci_inside_point7=bool(lo >= -.7 and hi <= .7),
                                    margin=margin, p_lower=lower, p_upper=upper, p=max(lower, upper)))
        def red(x):
            u = x[..., 0, :, 1, 30] - x[..., 1, :, 1, 30]
            return u[..., 0] - u[..., 1]
        theta = red(p)
        reps = red(whole)
        wlo, whi = np.percentile(red(within), (2.5, 97.5))
        lo, hi = np.percentile(reps, (2.5, 97.5))
        family2.append(dict(model=model, estimate=theta, whole_lo=lo, whole_hi=hi,
                            within_lo=wlo, within_hi=whi, p=monte_p(reps - theta, theta, "absolute")))
    for group in ([r for r in family1 if r["margin"] == 1.], [r for r in family1 if r["margin"] == .7], family2):
        for record, adjusted in zip(group, holm([r["p"] for r in group])):
            record["holm_p"] = float(adjusted)
    write_csv(DEST / "budget_curves.csv", values)
    write_csv(DEST / "square_equivalence.csv", family1)
    write_csv(DEST / "allocation_reduction.csv", family2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--input-root", type=Path, help="Repository root containing extensions/")
    ap.add_argument("--output", type=Path, default=HERE / "results")
    cfg = ap.parse_args()
    configure(cfg.input_root, cfg.output)
    DEST.mkdir(parents=True, exist_ok=True)
    protocol_sha = hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
    assert protocol_sha == (HERE / "protocol.sha256").read_text().split()[0]
    with ProcessPoolExecutor(cfg.workers, initializer=configure, initargs=(cfg.input_root, cfg.output)) as executor:
        all_models = list(executor.map(one_model, range(3)))
    timing, mechanisms = [], []
    rec = {}
    for i, (t, m, verified) in enumerate(all_models):
        timing.extend(t)
        mechanisms.extend(m)
        rec[STATES[i]] = verified
    write_csv(DEST / "timing.csv", timing)
    write_csv(DEST / "mechanism.csv", mechanisms)
    write_json(DEST / "verification.json", {"protocol_sha256": protocol_sha, "n": N, "draws_per_scheme": B,
        "axes": ["rule", "allocation", "changed_path", "budget"], "rule": RULES, "allocation": ALLOC,
        "changed_path": ACTIONS[1:], "budget": list(range(101)), "maximum_30pct_difference_from_v1.9.0_pp": rec,
        "zero_and_full_budget_checked_in_every_draw": True,
        "source_sha256": {name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in zip(STATES, SOURCE)}})
    summarize()


if __name__ == "__main__":
    main()
