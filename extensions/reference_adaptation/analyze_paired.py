"""Paired exact-budget reference contrasts and calibration-only forecasts."""
import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
P = HERE.parent
ACTIONS = ("continue", "horizontal", "square")
ALTERNATIVES = ("horizontal", "square")
BLOCKS = ("first", *ACTIONS)
DESIGNS = ("within_class", "whole_class")
STATES = ("released", "seed1", "seed2", "seed3", "seed4", "seed5")
TEST_METRICS = ("directed", "uniform", "directed_minus_uniform", "released_list", "common_complete")
FORECAST_METRICS = ("cal_uniform", "cal_directed", "uniform_error", "directed_error")


def json_text(value):
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json_text(value))
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def ordered_ids(manifest, split):
    group = "calibration" if split == "policy" else "test"
    rows = [r for r in records(manifest) if r["split"] == group]
    key = lambda r: (int(r["label"]), hashlib.sha256(("split/" + r["source_id"]).encode()).digest()[:8], r["source_id"])
    rows.sort(key=key)
    labels = np.array([int(r["label"]) for r in rows], dtype=np.int32)
    count = 10 if split == "policy" else 40
    assert np.array_equal(labels, np.repeat(np.arange(100, 1000), count))
    if split == "policy":
        rows = [r for i, r in enumerate(rows) if i % 10 >= 5]
        labels = labels.reshape(900, 10)[:, 5:].flatten()
    ids = [r["source_id"] for r in rows]
    assert len(set(ids)) == len(labels)
    return ids, labels


def aligned(path, ids, labels):
    table = records(path)
    by_id = {r["source_id"]:r for r in table}
    assert len(table) == len(by_id) == len(ids) and set(ids) == by_id.keys(), path
    rows = [by_id[i] for i in ids]
    np.testing.assert_array_equal([int(r["label"]) for r in rows], labels)
    return rows


@dataclass
class State:
    first: np.ndarray
    score: np.ndarray
    valid: np.ndarray
    follow: np.ndarray
    rank_order: np.ndarray
    difference: np.ndarray


def make_state(first, score, valid, follow):
    assert np.isfinite(score).all() and np.all((score > 0) & (score <= 1))
    order = np.argsort(score, kind="stable")
    effective = np.where(valid, follow, first)
    # Rows are horizontal minus continuation, square minus continuation.
    difference = effective[1:].astype(np.int8) - effective[0].astype(np.int8)
    return State(first, score, valid, effective, order, difference)


def read_new(datadir, manifest, split, states):
    ids, y = ordered_ids(manifest, split)
    tables = [aligned(datadir / split / b / "predictions.csv.gz", ids, y) for b in BLOCKS]
    ev = np.array([[str(r["evaluated"]).lower() in ("1", "true") for r in table] for table in tables])
    assert ev[0].all()
    outputs = []
    for s in range(len(states)):
        cname, mname = f"s{s}_class", f"s{s}_msp"
        pred = np.array([[int(r[cname]) for r in table] for table in tables], dtype=np.int16)
        assert np.all((pred[ev] >= 0) & (pred[ev] < 1000)) and np.all(pred[~ev] == -1)
        first = pred[0] == y
        score = np.array([float(r[mname]) for r in tables[0]])
        outputs.append(make_state(first, score, ev[1:], pred[1:] == y))
    return ids, outputs


def read_archive(folder, manifest):
    ids, y = ordered_ids(manifest, "test")
    rows = aligned(folder / "results/prefix_decisions.csv.gz", ids, y)
    first = np.array([int(r["first_class"]) for r in rows]) == y
    score = np.array([float(r["first_msp"]) for r in rows])
    valid = np.array([[bool(int(r[a+"_complete"])) for r in rows] for a in ACTIONS])
    follow = np.array([[int(r[a+"_class_if_requested"]) for r in rows] for a in ACTIONS]) == y
    state = make_state(first, score, valid, follow)
    req = np.zeros(len(y),bool)
    req[state.rank_order[:int(len(y)*.3)]] = True
    np.testing.assert_array_equal(req, [bool(int(r["request"])) for r in rows])
    return ids, state


def quota(weights, order):
    """Allocate exactly 30% of a multiset; duplicated boundary rows are split."""
    ordered = weights[order]
    quota_n = weights.size * 3 // 10
    assert weights.size % 10 == 0
    cum = np.cumsum(ordered,dtype=np.int32)
    end = np.searchsorted(cum, quota_n, side="left")
    q = np.zeros_like(weights)
    q[order[:end]] = ordered[:end]
    q[order[end]] = quota_n - (cum[end-1] if end else 0)
    return q


def measures(states, weights, *, calibration=False):
    n = weights.size
    q = [quota(weights, st.rank_order) for st in states]
    result = []
    for j, (st, req) in enumerate(zip(states, q)):
        # Correctness differences are ternary; all sums are exact int32.
        d = st.difference
        directed = d @ req * (100/n)
        uniform = d @ weights * (30/n)
        if calibration:
            result.append(np.stack([uniform, directed]))
        else:
            common = st.valid.all(axis=0)
            sample_n = weights @ common
            own_complete = d @ (req*common) * (100/sample_n)
            result.append(np.stack([directed, uniform, directed-uniform, d @ q[0] * (100/n), own_complete]))
    return np.stack(result)


def point_measures(states, *, calibration=False):
    return measures(states, np.ones(states[0].first.size, np.int32), calibration=calibration)


def stack_states(values):
    if len(values) == 1:
        return values
    avg = values[1:].mean(axis=0,keepdims=True)
    return np.concatenate([values, avg, avg-values[:1]])


def describe(ids, states, prefix):
    summary = []
    n = len(ids)
    one = np.ones(n, np.int32)
    released = quota(one,states[0].rank_order).astype(bool)
    for st in states:
        request = quota(one,st.rank_order).astype(bool)
        common = st.valid.all(axis=0)
        row = {"n":n, "requests":int(request.sum()), "requests_overlapping_released":int((released & request).sum()),
               "common_complete_n":int(common.sum()), "requests_common_complete":int((request & common).sum()),
               "first_correct_all":int(st.first.sum()), "first_pct_all":float(100*st.first.mean()),
               "first_pct_common":float(100*st.first[common].mean()), "actions":{}}
        for j, action in enumerate(ACTIONS):
            eff = st.follow[j]
            valid = st.valid[j]
            out = {"n_complete":int(valid.sum()), "requests_complete":int((valid & request).sum()),
                   "standalone_pct_common":float(100*eff[common].mean()),
                   "standalone_pct_available":float(100*eff[valid].mean()),
                   "accuracy_pct_all_with_fallback":float(100*eff.mean())}
            for key, gate in (("directed",request),("released_list",released)):
                fc = st.first[gate]
                sc = eff[gate]
                both = int((fc & sc).sum())
                rescued = int((~fc & sc).sum())
                lost = int((fc & ~sc).sum())
                neither = int((~fc & ~sc).sum())
                pred = np.where(gate,eff,st.first)
                assert both+rescued+lost+neither == gate.sum()
                assert int(pred.sum()) == row["first_correct_all"] + rescued - lost
                out[key]={"correct":int(pred.sum()),"accuracy_pct":float(100*pred.mean()),
                          "both":both,"rescued":rescued,"lost":lost,"neither":neither,
                          "rescue_given_first_wrong_pct":float(100*rescued/(rescued+neither)),
                          "loss_given_first_correct_pct":float(100*lost/(lost+both))}
                if j:
                    retained=st.follow[0,gate]
                    out[key]["versus_continuation"]={
                        "both_correct":int((sc & retained).sum()),
                        "alternative_only_correct":int((sc & ~retained).sum()),
                        "continuation_only_correct":int((~sc & retained).sum()),
                        "neither_correct":int((~sc & ~retained).sum())}
            row["actions"][action]=out
        summary.append(row)
    return {name:r for name,r in zip(prefix,summary)}


def seal(args, names):
    ids, states = read_new(args.inputs, args.manifest, "policy", names)
    values = stack_states(point_measures(states, calibration=True))
    state_names = extended_names(names)
    by_state = {}
    for j, s in enumerate(state_names):
        by_state[s] = {a:{"uniform":values[j,0,k],"directed":values[j,1,k]} for k,a in enumerate(ALTERNATIVES)}
    info = {"n_policy":len(ids), "quota":len(ids)*3//10, "forecast_pp":by_state,
            "statistical_protocol_sha256":digest(HERE / "STATISTICAL_PROTOCOL.md"),
            "manifest_sha256":digest(args.manifest),
            "source_csv_sha256":{b:digest(args.inputs/"policy"/b/"predictions.csv.gz") for b in BLOCKS}}
    target = args.results / "forecast_seal.json"
    if target.exists():
        previous = json.loads(target.read_text())
        assert {k:v for k,v in previous.items() if k != "sealed_utc"} == info, "Changed sealed inputs"
    else:
        info["sealed_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(target,info)
    print(f"Verified calibration forecast seal {target} {digest(target)}",flush=True)
    return states


def extended_names(names):
    return list(names) + (["adapted_mean","adapted_minus_released"] if len(names)>1 else [])


def joined(states_test, states_cal, w_test, w_cal):
    test = measures(states_test,w_test)
    if states_cal is None:
        return stack_states(test)
    cal = measures(states_cal,w_cal,calibration=True)
    return stack_states(np.concatenate([test, cal, cal-test[:,:1]],axis=1))


def sample_weights(kind, test_rng, cal_rng):
    if kind == "within_class":
        def within(rng, n):
            ids = (n*np.arange(900)[:,None] + rng.integers(n,size=(900,n))).flatten()
            return np.bincount(ids,minlength=900*n).astype(np.int32)
        return within(test_rng,40), within(cal_rng,5)
    w = np.bincount(test_rng.integers(900,size=900),minlength=900).astype(np.int32)
    return np.repeat(w,40),np.repeat(w,5)


def check_archive(points, old, key):
    source = json.loads((old/"results/comparison.json").read_text())["prefix"]["stats"]
    for metric, old_key in {"directed":"all.directed","uniform":"all.uniform","directed_minus_uniform":"all.interaction",
                            "common_complete":"common_complete.directed"}.items():
        for a in ALTERNATIVES:
            row = points[key][a][metric]
            ref = source[old_key+"."+a+"_minus_continue"]
            for field in ("estimate","within_class_ci95","whole_class_ci95"):
                np.testing.assert_allclose(row[field],ref[field],atol=1e-10,rtol=0,err_msg=f"{old_key} {a} {field}")


def run(args, *, archived=False, convnext=False):
    names = ("convnext",) if convnext else STATES[:1] if archived else STATES
    old = args.old_convnext if convnext else args.old_hist
    states_cal = seal(args,names) if not archived else None
    old_ids, old_state = read_archive(old,args.manifest)
    if archived or convnext:
        ids, states_test = old_ids, [old_state]
    else:
        ids, states_test = read_new(args.inputs,args.manifest,"test",names)
        assert ids == old_ids
        for attr in ("first","valid","follow"):
            np.testing.assert_array_equal(getattr(states_test[0],attr),getattr(old_state,attr))
        np.testing.assert_array_equal(states_test[0].rank_order[:10800],old_state.rank_order[:10800])
    metric_names = list(TEST_METRICS) + (list(FORECAST_METRICS) if states_cal else [])
    state_names = extended_names(names)
    point = joined(states_test,states_cal,np.ones(36000,np.int32),np.ones(4500,np.int32))
    result = {s:{a:{metric:{"estimate":float(point[i,j,k])} for j,metric in enumerate(metric_names)}
                 for k,a in enumerate(ALTERNATIVES)} for i,s in enumerate(state_names)}
    args.results.mkdir(parents=True,exist_ok=True)
    write_json(args.results/"test_counts.json",describe(ids,states_test,names))
    if states_cal:
        ids_cal,_ = ordered_ids(args.manifest,"policy")
        write_json(args.results/"policy_counts.json",describe(ids_cal,states_cal,names))
    write_json(args.results/"point_estimates.json",result)
    write_json(args.results/"axes.json",{"state":state_names,"metric":metric_names,"alternative":ALTERNATIVES,
                                       "draw_axes":["draw","state","metric","alternative"]})
    for design in DESIGNS:
        rng = np.random.default_rng(2026113001 if design=="within_class" else 2026113002)
        cal_rng = np.random.default_rng(2026120101)
        draws = np.empty((2000,*point.shape))
        for b in range(len(draws)):
            w_test,w_cal = sample_weights(design,rng,cal_rng)
            draws[b]=joined(states_test,states_cal,w_test,w_cal)
        np.save(args.results/(design+".npy"),draws,allow_pickle=False)
        limits=np.quantile(draws,[.025,.975],axis=0)
        for i,s in enumerate(state_names):
            for j,m in enumerate(metric_names):
                for k,a in enumerate(ALTERNATIVES):
                    result[s][a][m][design+"_ci95"] = limits[:,i,j,k].tolist()
        print(design, args.results, flush=True)
    check_archive(result,old,names[0])
    write_json(args.results/"paired.json",result)
    print("Verified released point estimates and both interval designs",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group()
    group.add_argument("--seal",action="store_true",help="Freeze forecasts using calibration data only")
    group.add_argument("--archived",action="store_true",help="Reproduce published estimates from test data only")
    ap.add_argument("--convnext",action="store_true",help="Additional released DiST ConvNeXt diagnostic")
    ap.add_argument("--inputs",type=Path)
    ap.add_argument("--manifest",type=Path,default=P/"full-confirmation/checks/split_manifest.csv")
    ap.add_argument("--old-hist",type=Path,default=P/"revision-reference-continuation")
    ap.add_argument("--old-convnext",type=Path,default=P/"revision-convnext-reference")
    ap.add_argument("--results",type=Path)
    args=ap.parse_args()
    args.inputs=args.inputs or (HERE/"outputs/convnext" if args.convnext else HERE/"outputs")
    args.results=args.results or HERE/("convnext_results" if args.convnext else "results")
    if args.archived:
        args.results=args.results/"archive_check"
    if args.seal:
        seal(args,("convnext",) if args.convnext else STATES)
    else:
        run(args,archived=args.archived,convnext=args.convnext)


if __name__=="__main__":
    main()
