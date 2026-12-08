"""Paired comparisons of replacement and mean probabilities at a 30% request budget."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ACTIONS = ("continue", "horizontal", "square")
RULES = ("replace", "average")
N, K = 36000, 10800


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def block(folder, action, ids, labels, state):
    folder = folder / action
    path = folder / "predictions.csv"
    rows = records(path if path.is_file() else path.with_suffix(".csv.gz"))
    index = {r["source_id"]: i for i, r in enumerate(rows)}
    assert len(index) == len(rows) == N and set(ids) == index.keys()
    positions = np.array([index[s] for s in ids])
    rows = [rows[i] for i in positions]
    np.testing.assert_array_equal(labels, [int(r["label"]) for r in rows])
    ok = np.array([r["evaluated"].lower() in ("1", "true") for r in rows])
    starts, stops = (np.array([int(r[k]) for r in rows]) for k in ("start", "stop"))
    assert np.all(starts[ok] == (30000 if action == "continue" else 0))
    if action == "first":
        assert ok.all() and np.all((stops > 0) & (stops <= 30000))
    else:
        assert np.all((stops - starts)[ok] == 30000)
    filename, cls, conf = "logits.npy", "prediction", "msp"
    if state is not None:
        filename, cls, conf = f"logits_s{state}.npy", f"s{state}_class", f"s{state}_msp"
    logits = np.load(folder / filename, mmap_mode="r")
    assert logits.shape == (N, 1000)
    probs = np.zeros((N, 1000), np.float64)
    pred = np.array([int(r[cls]) for r in rows])
    score = np.array([float(r[conf]) if valid else np.nan for r, valid in zip(rows, ok)])
    for offset in range(0, N, 256):
        sl = slice(offset, offset + 256)
        use = ok[sl]
        x = logits[positions[sl]].astype(np.float64)
        assert np.isfinite(x[use]).all() and np.isnan(x[~use]).all()
        if use.any():
            x = x[use]
            x -= x.max(axis=1, keepdims=True)
            np.exp(x, out=x)
            x /= x.sum(axis=1, keepdims=True)
            probs[sl][use] = x
            np.testing.assert_array_equal(x.argmax(1), pred[sl][use])
            np.testing.assert_allclose(x.max(1), score[sl][use], atol=2e-6, rtol=2e-6)
    return ok, pred, score, probs


def metrics(weights, rank, contrasts):
    ordered = weights[rank]
    q = np.empty_like(weights)
    q[rank] = np.minimum(ordered, np.maximum(K - np.cumsum(ordered) + ordered, 0))
    assert q.sum() == K
    directed = (q @ contrasts) * (100 / N)
    uniform = (weights @ contrasts) * (30 / N)
    return np.r_[directed, uniform, directed - uniform, directed[3] - directed[1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "manifest", "requested", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--histogram-seed", type=int)
    parser.add_argument("--bootstrap", action="store_true")
    args = parser.parse_args()
    test = sorted((r for r in records(args.manifest) if r["split"] == "test"),
                  key=lambda r: (int(r["label"]), hashlib.sha256(("split/"+r["source_id"]).encode()).digest()[:8], r["source_id"]))
    ids = [r["source_id"] for r in test]
    labels = np.array([int(r["label"]) for r in test])
    assert len(set(ids)) == N
    np.testing.assert_array_equal(labels, np.repeat(np.arange(100,1000),40))
    _, first, score, p = block(args.inputs, "first", ids, labels, args.histogram_seed)
    rank = np.lexsort((np.asarray(ids), score))
    gate = np.zeros(N, dtype=bool)
    gate[rank[:K]] = True
    frozen = args.requested.read_text().splitlines()
    assert len(frozen) == K and set(frozen) == {ids[i] for i in rank[:K]}
    first_ok = first == labels
    columns = {"source_id": ids, "label": labels, "first_class": first,
               "first_msp": score, "requested": gate.astype(int)}
    summary = {"n":N,"requests":K,"first_correct":int(first_ok.sum()),"policies":{}}
    changes = {}
    for a in ACTIONS:
        ok, pred, _, other = block(args.inputs, a, ids, labels, args.histogram_seed)
        columns[a + "_complete"] = ok.astype(int)
        fused = np.empty(N, np.int32)
        for offset in range(0, N, 256):
            sl = slice(offset, offset+256)
            fused[sl] = (other[sl] + p[sl]).argmax(1)
        del other
        for rule, choice in zip(RULES,(pred,fused)):
            eff = np.where(ok, choice, first)
            columns[a+"_"+rule+"_if_requested"] = eff
            correct = np.where(gate,eff,first) == labels
            changes[rule,a] = (eff == labels).astype(np.int8) - first_ok
            rescues, losses = int(sum(correct & ~first_ok)), int(sum(~correct & first_ok))
            assert correct.sum() == first_ok.sum() + rescues - losses
            summary["policies"][rule+"."+a] = dict(correct=int(correct.sum()),
                accuracy_pct=100*correct.mean(), completed=int((gate & ok).sum()),
                rescues=rescues, losses=losses,
                correct_third_class=int((gate & ok & ~first_ok & (pred != labels) & correct).sum()))
    args.output.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output/"decisions.csv.gz","wt",newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))
    contrasts = np.stack([changes[r,a]-changes[r,"continue"] for r in RULES
                          for a in ("horizontal","square")],axis=1).astype(np.int32)
    names = [f"{allocation}.{r}.{a}_minus_continue" for allocation in
             ("directed","uniform","directed_minus_uniform") for r in RULES
             for a in ("horizontal","square")]
    names.append("directed.square_minus_continue.average_minus_replace")
    summary["metrics"] = {k:{"estimate":float(v)} for k,v in
                          zip(names,metrics(np.ones(N,np.int32),rank,contrasts))}
    if args.bootstrap:
        draws = {}
        for design, seed in (("within_class",2026113001),("whole_class",2026113002)):
            rng=np.random.default_rng(seed)
            values=[]
            for _ in range(2000):
                if design=="whole_class":
                    weights=np.repeat(np.bincount(rng.integers(900,size=900),minlength=900),40)
                else:
                    idx=(40*np.arange(900)[:,None]+rng.integers(40,size=(900,40))).ravel()
                    weights=np.bincount(idx,minlength=N)
                values.append(metrics(weights.astype(np.int32),rank,contrasts))
            draws[design]=np.asarray(values)
            for i,key in enumerate(names):
                summary["metrics"][key][design+"_95"]=np.percentile(draws[design][:,i],[2.5,97.5]).tolist()
        np.savez_compressed(args.output/"paired_draws.npz",columns=np.array(names),**draws)
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
