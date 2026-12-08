"""Recompute decisions and independent selected bootstrap draws from aligned v1.8.0 records."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from prepare import STATES, write_json


def independently_fit(x, y):
    z = (x - x.mean()) / x.std()
    design = np.column_stack((np.ones(len(y)), z))
    theta = np.zeros(2)
    ridge = np.diag([0., 1.])
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(design @ theta, -50, 50)))
        gradient = design.T @ (p - y) + ridge @ theta
        hessian = design.T @ ((p*(1-p))[:,None] * design) + ridge
        step = np.linalg.solve(hessian, gradient)
        theta -= step
        if np.max(np.abs(step)) < 1e-12:
            break
    assert np.max(np.abs(gradient)) < 1e-6
    return x.mean(), x.std(), *theta


def evaluate(state, ix, ic, labels, policy_labels, policy, test):
    # Work directly with duplicated source indices, not allocation/fit weights.
    y = labels[ix]
    first = test["pred"][0,ix]
    msp = test["msp"][0,ix]
    order = np.lexsort((ix,msp))
    gate = np.zeros(len(ix),bool)
    gate[order[:10800]] = True
    assert gate.sum() == 10800
    fc = first == y
    result = []
    predicted = []
    params = []
    for j in range(3):
        valid = test["complete"][1+j,ix]
        follow = test["pred"][1+j,ix]
        pc = policy["pred"][0,ic] == policy_labels[ic]
        hc = policy["pred"][1+j,ic] == policy_labels[ic]
        discord = policy["complete"][1+j,ic] & (pc != hc)
        diff = (policy["msp"][0,ic] - policy["msp"][1+j,ic])[discord]
        cen,scale,b,a = independently_fit(diff,pc[discord].astype(float))
        params.append([cen,scale,b,a])
        keep = b + a*(msp - test["msp"][1+j,ix] - cen)/scale >= 0
        repl = np.where(valid, follow, first)
        pred = np.stack([repl, test["average"][j,ix], np.where(keep,first,repl)])
        predicted.append(pred)
        values = []
        for h in pred:
            ch = h == y
            direct = 100*np.where(gate,ch,fc).mean()
            uniform = 100*(.7*fc.mean()+.3*ch.mean())
            values.append([direct, uniform, direct-uniform])
        result.append(values)
    actions = np.stack(result,axis=2)
    return np.concatenate((actions,actions[:,:,1:]-actions[:,:,:1]),axis=2), predicted, gate, params


def load_npz(path):
    with np.load(path) as handle:
        return {k:handle[k] for k in handle.files}


def main(inputs, out):
    source = load_npz(inputs/"test_sources.npz")
    y = source["label"]
    yc = load_npz(inputs/"policy_sources.npz")["label"]
    point = np.load(out/"point.npy")
    draws = [np.load(out/(d+".npy"),mmap_mode="r") for d in ("within_class","whole_class")]
    assert all(a.shape == (2000,8,3,3,5) for a in draws)
    for v in [point,*draws]:
        np.testing.assert_allclose(v[...,7,:,:,:], np.mean(v[...,1:6,:,:,:],axis=-4), atol=1e-13, rtol=0)
    check_ix = [0,1,57,1827,1999]
    chosen = [[] for _ in draws]
    for j in range(2):
        trng = np.random.default_rng(2026113001 + j)
        crng = np.random.default_rng(2026120101)
        for i in range(2000):
            if j == 0:
                ti = (40*np.arange(900)[:,None] + trng.integers(40,size=(900,40))).ravel()
                ci = (5*np.arange(900)[:,None] + crng.integers(5,size=(900,5))).ravel()
            else:
                classes = trng.integers(900,size=900)
                ti = (40*classes[:,None] + np.arange(40)).ravel()
                ci = (5*classes[:,None] + np.arange(5)).ravel()
            if i in check_ix:
                chosen[j].append((i,ti,ci))
    worst = 0.
    for s, name in enumerate(STATES):
        test, cal = [load_npz(inputs/f"{name}_{split}.npz") for split in ("test","policy")]
        observed, pred, req, params = evaluate(name,np.arange(len(y)),np.arange(len(yc)),y,yc,cal,test)
        np.testing.assert_allclose(observed,point[s],atol=1e-12,rtol=0)
        with gzip.open(out/f"decisions_{name}.csv.gz","rt", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows)==36000 and [r["source_id"] for r in rows] == list(source["source_id"])
        np.testing.assert_array_equal([int(r["request"]) for r in rows], req)
        for a, action in enumerate(("continue","horizontal","square")):
            for k, rule in enumerate(("replacement","average","selector")):
                np.testing.assert_array_equal([int(r[f"{action}_{rule}"]) for r in rows],pred[a][k])
        for j, selected in enumerate(chosen):
            for i,ti,ci in selected:
                direct, _, _, _ = evaluate(name,ti,ci,y,yc,cal,test)
                err = np.max(np.abs(direct-draws[j][i,s]))
                assert err < 1e-12, (name,i,err)
                worst = max(worst,float(err))
    info = {"verified_complete_test_sources_per_state":len(y),"states":len(STATES),"decision_cells_checked":len(y)*len(STATES)*3*3,
            "draw_indices_verified_independently_per_design":check_ix, "draw_designs":2,
            "scores_verified_per_draw":len(STATES)*3*3*5, "maximum_pointwise_draw_error_pp":worst}
    write_json(out/"decision_verification.json",info)
    print(info)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    main(args.inputs,args.output)
