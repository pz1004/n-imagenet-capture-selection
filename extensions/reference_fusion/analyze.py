"""Refit calibrated keep-first rules and compare matched reference follow-ups."""
import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from prepare import STATES, write_json

ACTIONS = ("continue", "horizontal", "square")
RULES = ("replacement", "average", "selector")
DESIGNS = ("within_class", "whole_class")
MODEL_ROWS = (*STATES, "adapted_mean")
METRICS = ("continue_accuracy", "horizontal_accuracy", "square_accuracy", "horizontal_minus_continue", "square_minus_continue")
ALLOCATIONS = ("directed", "uniform", "directed_minus_uniform")


def logistic(x, y, weights):
    """One standardized predictor with an unpenalized intercept and unit ridge slope."""
    total = weights.sum()
    mean = np.dot(weights, x) / total
    sd = np.sqrt(np.dot(weights, (x - mean) ** 2) / total)
    z = (x - mean) / sd
    b, a = 0., 0.
    for _ in range(50):
        prob = 1. / (1. + np.exp(-np.clip(b + a*z, -40., 40.)))
        residual = weights * (y - prob)
        g0, g1 = residual.sum(), residual @ z - a
        if max(abs(g0), abs(g1)) < 1e-8:
            return np.array([mean, sd, b, a])
        curv = weights * prob * (1.0 - prob)
        h00, h01, h11 = curv.sum(), curv @ z, 1. + curv @ (z*z)
        det = h00*h11 - h01*h01
        b += (h11*g0 - h01*g1) / det
        a += (h00*g1 - h01*g0) / det
    raise RuntimeError("Selector fit did not converge")


class State:
    def __init__(self, folder, name):
        self.name = name
        policy = np.load(folder / f"{name}_policy.npz")
        test = np.load(folder / f"{name}_test.npz")
        self.source = np.load(folder / "test_sources.npz")
        ycal = np.load(folder / "policy_sources.npz")["label"]
        y = self.source["label"]
        self.first_class = test["pred"][0]
        self.valid = test["complete"][1:]
        self.follow = test["pred"][1:]
        self.first = self.first_class == y
        self.first_msp = test["msp"][0]
        self.order = np.argsort(self.first_msp, kind="stable")
        self.delta = self.first_msp - test["msp"][1:]
        self.replacement = np.where(self.valid, self.follow, self.first_class)
        self.average = test["average"]
        self.static = np.stack([self.replacement == y, self.average == y]).astype(np.int8)
        self.base = self.first.astype(np.int8)
        self.xy_cal = []
        for i in range(3):
            fc = policy["pred"][0] == ycal
            hc = policy["pred"][1+i] == ycal
            valid = policy["complete"][1+i] & (fc != hc)
            rows = np.flatnonzero(valid)
            self.xy_cal.append((rows, (policy["msp"][0] - policy["msp"][1+i])[rows], fc[rows].astype(float)))

    def selector(self, cal_weights):
        params = np.stack([logistic(x,y,cal_weights[rows]) for rows,x,y in self.xy_cal])
        mean, sd, b, a = params.T
        keep = b[:, None] + a[:, None] * ((self.delta - mean[:, None]) / sd[:, None]) >= 0
        return keep | ~self.valid, params

    def quota(self, w):
        in_order = w[self.order]
        cum = np.cumsum(in_order, dtype=np.int32)
        budget = len(w) * 3 // 10
        j = np.searchsorted(cum, budget, side="left")
        req = np.zeros_like(w)
        req[self.order[:j]] = in_order[:j]
        req[self.order[j]] = budget - (cum[j-1] if j else 0)
        return req

    def evaluate(self, wc, wt, details=False):
        keep, params = self.selector(wc)
        selected = np.where(keep, self.base, self.static[0])
        req = self.quota(wt)
        correctness = np.concatenate((self.static, selected[None]), axis=0)
        gain = correctness - self.base
        first = np.dot(wt, self.base) * (100. / len(wt))
        directed = first + (gain @ req) * (100. / len(wt))
        uniform = first + (gain @ wt) * (30. / len(wt))
        output = []
        for acc in (directed, uniform, directed - uniform):
            output.append(np.column_stack((acc, acc[:,1] - acc[:,0], acc[:,2] - acc[:,0])))
        result = np.stack(output, axis=1)
        if not details:
            return result
        return result, req.astype(bool), np.where(keep, self.first_class, self.follow), params

    def record(self, dest, req, selector_pred, params):
        y = self.source["label"]
        first = self.first
        decisions = (self.replacement, self.average, selector_pred)
        acc = lambda correct: float(100*np.mean(correct))
        out = {"first_correct": int(first.sum()), "first_accuracy": acc(first), "requested": int(req.sum()), "actions": {}}
        for j, action in enumerate(ACTIONS):
            item = {"complete_requests": int((self.valid[j] & req).sum()), "eligible_discordant_policy_pairs": len(self.xy_cal[j][0]),
                    "calibration_mean_sd_intercept_slope": params[j].tolist(),
                    "either_input_top1_ceiling": acc(first | (req & self.valid[j] & (self.follow[j] == y)))}
            for rule, pred in zip(RULES, decisions):
                correct = np.where(req, pred[j] == y, first)
                rescued = int((correct & ~first).sum())
                lost = int((~correct & first).sum())
                assert int(correct.sum()) == int(first.sum()) + rescued - lost
                item[rule] = {"correct": int(correct.sum()), "accuracy": acc(correct), "rescued": rescued, "lost": lost,
                              "third_class_correct": int((req & ~first & (self.follow[j] != y) & correct).sum())}
            out["actions"][action] = item
        any_action = (self.average == y).any(axis=0)
        out["three_action_known_outcome_ceiling_average"] = acc(np.where(req, any_action, first))
        with gzip.open(dest / f"decisions_{self.name}.csv.gz", "wt", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["source_id","label","first_class","first_msp","request",
                             *[a + "_" + k for a in ACTIONS for k in ("complete","follow_class","replacement","average","selector")]])
            for i, sid in enumerate(self.source["source_id"]):
                row = [sid, int(y[i]), int(self.first_class[i]), self.first_msp[i], int(req[i])]
                for j in range(3):
                    row.extend([int(self.valid[j,i]), int(self.follow[j,i]), *[int(d[j,i]) for d in decisions]])
                writer.writerow(row)
        write_json(dest / f"counts_{self.name}.json", out)


def sample_weights(design, trng, crng):
    def within(rng, n):
        ix = (n*np.arange(900)[:,None] + rng.integers(n, size=(900,n))).ravel()
        return np.bincount(ix, minlength=900*n).astype(np.int32)
    if design == "within_class":
        wt, wc = within(trng,40), within(crng,5)
    else:
        classes = np.bincount(trng.integers(900,size=900), minlength=900).astype(np.int32)
        wt, wc = np.repeat(classes,40), np.repeat(classes,5)
    return wc, wt


def run_state(task):
    folder, dest, name, n = task
    state = State(folder, name)
    p, req, pred, params = state.evaluate(np.ones(4500, np.int32), np.ones(36000, np.int32), details=True)
    state.record(dest, req, pred, params)
    np.save(dest / f"point_{name}.npy", p)
    print(name, "square minus continuation (replacement/average/selector)", p[:,0,4], flush=True)
    for di, design in enumerate(DESIGNS):
        rng = np.random.default_rng(2026113001 + di)
        cal_rng = np.random.default_rng(2026120101)
        draws = np.empty((n,*p.shape))
        for i in range(n):
            wc, wt = sample_weights(design, rng, cal_rng)
            draws[i] = state.evaluate(wc, wt)
        np.save(dest / f"{design}_{name}.npy", draws)
    return name


def summary(dest, assets):
    def stack(prefix):
        state_axis = 0 if prefix == "point" else 1
        each = [np.load(dest / f"{prefix}_{s}.npy") for s in STATES]
        each.append(np.mean(each[1:6], axis=0))
        return np.stack(each, axis=state_axis)
    p = stack("point")
    boot = [stack(d) for d in DESIGNS]
    for design, arr in zip(DESIGNS, boot):
        np.save(dest / f"{design}.npy", arr)
    np.save(dest / "point.npy", p)
    write_json(dest / "axes.json", {"draw_axes": ["bootstrap","state","rule","allocation","metric"],
               "state": MODEL_ROWS, "rule": RULES, "allocation": ALLOCATIONS, "metric": METRICS})
    old = ZipFile(assets / "capture-selection-results-v1.8.0.zip")
    largest_error = 0.
    for d, arr in zip(DESIGNS, boot):
        for fam, pairs in (("histogram", [(i,i) for i in range(6)] + [(6,7)]), ("convnext", [(0,6)])):
            prior = np.load(BytesIO(old.read(f"extensions/reference_adaptation/results/{fam}/{d}.npy")))
            for old_i, new_i in pairs:
                original = prior[:len(arr),old_i,:3,:]
                current = arr[:,new_i,0,:,3:]
                largest_error = max(largest_error, float(np.max(np.abs(original - current))))
                np.testing.assert_allclose(original, current, atol=5e-12, rtol=0)
    write_json(dest/"bootstrap_verification.json", {"draws_per_design": len(boot[0]), "maximum_absolute_replacement_error_pp": largest_error,
               "state_rows_checked": len(MODEL_ROWS), "allocations_per_row": 3, "contrasts": 2})
    header = ("state","rule","comparison","allocation","metric","estimate","within_low","within_high","whole_low","whole_high","five_seed_sd","five_seed_min","five_seed_max")
    with (dest/"estimates.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for rule_i, rule in enumerate(RULES):
            for delta in ([False] if rule_i == 0 else [False,True]):
                obs = p[:,rule_i] - p[:,0] if delta else p[:,rule_i]
                draw = [(v[:,:,rule_i] - v[:,:,0]) if delta else v[:,:,rule_i] for v in boot]
                limits = [np.quantile(v,[.025,.975],axis=0) for v in draw]
                for s,state in enumerate(MODEL_ROWS):
                    for j,allocation in enumerate(ALLOCATIONS):
                        for k,m in enumerate(METRICS):
                            seeds = obs[1:6,j,k]
                            spread = [float(np.std(seeds, ddof=1)), float(min(seeds)), float(max(seeds))] if state == "adapted_mean" else [""]*3
                            writer.writerow([state,rule,"change_from_replacement" if delta else "absolute",allocation,m,obs[s,j,k],
                                             *[v[i,s,j,k] for v in limits for i in range(2)],*spread])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for state_name in ex.map(run_state, [(args.inputs,args.output,s,args.draws) for s in STATES]):
            print("Finished",state_name,flush=True)
    summary(args.output, args.assets)
