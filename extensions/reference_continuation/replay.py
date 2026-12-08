"""Replay the reference-continuation comparison on the frozen evaluation photographs."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
ROOT = HERE.parents[1]
N = 36000
K = 10800


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def col(table, name, dtype):
    return np.array([r[name] for r in table], dtype=dtype)


def cohort():
    path = ROOT / "data/source_index.csv"
    records = [r for r in rows(path) if r["split"] == "test" and r["cohort"] == "full"]
    records.sort(
        key=lambda r: (
            int(r["label"]),
            hashlib.sha256(("split/" + r["source_id"]).encode()).digest()[:8],
            r["source_id"],
        )
    )
    ids = [r["source_id"] for r in records]
    labels = col(records, "label", int)
    assert len(set(ids)) == len(ids) == N
    np.testing.assert_array_equal(labels, np.repeat(np.arange(100, 1000), 40))
    return ids, labels


def verify_window(asset, mode):
    folder = asset / mode
    table = rows(folder / "predictions.csv")
    values = np.load(folder / "logits.npy", mmap_mode="r", allow_pickle=False)
    assert values.shape == (len(table), 1000) and len(table) == N and values.dtype == np.float32
    for begin in range(0, N, 256):
        block = table[begin : begin + 256]
        available = np.array([r["evaluated"] == "1" for r in block])
        logits = values[begin : begin + len(block)]
        assert np.isfinite(logits[available]).all() and np.isnan(logits[~available]).all()
        z = logits[available].astype(float)
        if len(z):
            msp = 1 / np.exp(z - z.max(axis=1, keepdims=True)).sum(axis=1)
            np.testing.assert_array_equal(
                z.argmax(1), [int(r["prediction"]) for r in block if r["evaluated"] == "1"]
            )
            np.testing.assert_allclose(
                msp, [float(r["msp"]) for r in block if r["evaluated"] == "1"], rtol=0, atol=2e-15
            )
        for r in block:
            n = int(r["raw_events"])
            start = min(30000, n) if mode in ("continue", "hash_continue") else 0
            if mode == "hash_continue":
                fraction = int.from_bytes(
                    hashlib.sha256(("crop/" + r["source_id"]).encode()).digest()[:8], "big"
                )
                start += fraction * (n - start + 1) // 2**64
            stop = min(start + 30000, n)
            assert (int(r["start"]), int(r["stop"])) == (start, stop)
            assert (r["evaluated"] == "1") == (mode == "first" or stop - start == 30000)
            if r["evaluated"] == "0":
                assert int(r["prediction"]) == -1 and r["msp"] == ""
    return table


def align(source, ids, labels):
    by_id = {r["source_id"]: r for r in source}
    assert len(by_id) == len(source) == len(ids)
    ordered = [by_id[k] for k in ids]
    np.testing.assert_array_equal(labels, col(ordered, "label", int))
    return ordered


def verify_bridge(asset, condition, ids, labels):
    folder = asset / "test" / condition
    source = rows(folder / "predictions.csv")
    vectors = np.load(folder / "logits.npy", mmap_mode="r", allow_pickle=False)
    assert vectors.shape == (len(source), 1000) and vectors.dtype == np.float32
    for begin in range(0, len(source), 256):
        block = source[begin : begin + 256]
        z = np.asarray(vectors[begin : begin + len(block)], dtype=float)
        assert np.isfinite(z).all() and all(r["split"] == "test" for r in block)
        np.testing.assert_array_equal(z.argmax(1), col(block, "prediction", int))
        msp = 1 / np.exp(z - z.max(axis=1, keepdims=True)).sum(1)
        np.testing.assert_allclose(msp, col(block, "msp", float), rtol=2e-6, atol=1e-9)
    return align(source, ids, labels)


def load_case(case, ids, labels, windows):
    table = rows(OUT / f"{case}_decisions.csv.gz")
    assert [r["source_id"] for r in table] == ids
    np.testing.assert_array_equal(labels, col(table, "label", int))
    first = col(table, "first_class", int)
    msp = col(table, "first_msp", float)
    order = np.argsort(msp, kind="stable")
    request = np.zeros(N, bool)
    request[order[:K]] = True
    np.testing.assert_array_equal(request, col(table, "request", int))
    if case == "prefix":
        frozen = json.loads((HERE / "provenance.json").read_text())["mask"]
        text = "".join(ids[i] + "\n" for i in order[:K])
        assert hashlib.sha256(text.encode()).hexdigest() == frozen["sha256"]
        names = ["continue", "horizontal", "square"]
        first_window = "first"
    else:
        earlier = align(rows(ROOT / "extensions/variant5/results/histogram_decisions.csv.gz"), ids, labels)
        np.testing.assert_array_equal(request, col(earlier, "quota_req", int))
        np.testing.assert_array_equal(first, col(earlier, "vertical", int))
        np.testing.assert_array_equal(
            col(table, "square_class_if_requested", int), col(earlier, "variant5", int)
        )
        names = ["continue", "square"]
        first_window = "hash_vertical"
    if first_window in windows:
        np.testing.assert_array_equal(first, col(windows[first_window], "prediction", int))
        np.testing.assert_array_equal(msp, col(windows[first_window], "msp", float))
    valid, effective = {}, {}
    for name in names:
        valid[name] = col(table, name + "_complete", int).astype(bool)
        pred = col(table, name + "_class_if_requested", int)
        final = np.where(request, pred, first)
        np.testing.assert_array_equal(final, col(table, name + "_final_class", int))
        mode = name if case == "prefix" else ("hash_continue" if name == "continue" else "hash_square")
        if mode != "hash_square":
            np.testing.assert_array_equal(pred[~valid[name]], first[~valid[name]])
        if mode in windows:
            source = windows[mode]
            evaluated = (
                col(source, "used_events", int) == 30000
                if mode == "hash_square"
                else col(source, "evaluated", int)
            )
            np.testing.assert_array_equal(valid[name], evaluated)
            raw = col(source, "prediction", int)
            np.testing.assert_array_equal(pred, np.where(raw < 0, first, raw))
        effective[name] = pred
    common = np.logical_and.reduce(list(valid.values()))
    np.testing.assert_array_equal(common, col(table, "common_complete", int))
    return dict(
        ids=ids,
        y=labels,
        vp=first,
        request=request,
        valid=valid,
        effective=effective,
        common=common,
        order=order,
    )


def paired_outcomes(case):
    r = case["request"]
    y = case["y"]
    first = case["vp"] == y
    sq = case["effective"]["square"] == y
    continuation = case["effective"]["continue"] == y

    def table(subset):
        return {
            "both_correct": int((subset & sq & continuation).sum()),
            "square_only_correct": int((subset & sq & ~continuation).sum()),
            "continuation_only_correct": int((subset & ~sq & continuation).sum()),
            "both_incorrect": int((subset & ~sq & ~continuation).sum()),
        }

    overall = table(r)
    square_only = overall["square_only_correct"]
    continuation_only = overall["continuation_only_correct"]
    return {
        "window": "prefix",
        "requests": int(r.sum()),
        "all_requested": overall,
        "first_incorrect_requested": table(r & ~first),
        "first_correct_requested": table(r & first),
        "discordant_correctness": square_only + continuation_only,
        "square_minus_continuation_correct": square_only - continuation_only,
        "accuracy_difference_pp_all_sources": 100 * (square_only - continuation_only) / len(y),
    }


def measures(case):
    first = (case["vp"] == case["y"]).astype(int)
    effects = {k: (p == case["y"]).astype(int) - first for k, p in case["effective"].items()}
    cols = {}
    names = list(effects)
    for name in names:
        cols[name + "_gain"] = effects[name]
    for name in names:
        if name != "continue":
            cols[name + "_minus_continue"] = effects[name] - effects["continue"]
    matrix = np.ascontiguousarray(np.column_stack(list(cols.values())), dtype=float)
    return list(cols), matrix


def cases_summary(case):
    q = case["request"]
    first = case["vp"] == case["y"]
    out = {}
    for name, eligible in (("all", np.ones(N, bool)), ("common_complete", case["common"])):
        req = q & eligible
        n = eligible.sum()
        correct_first = (first & eligible).sum()
        cand = {}
        for path, follow in case["effective"].items():
            second = follow == case["y"]
            gains = int((req & second & ~first).sum())
            losses = int((req & ~second & first).sum())
            final = int((np.where(q, second, first) & eligible).sum())
            assert final == correct_first + gains - losses
            cand[path] = {
                "attempts": int(req.sum()),
                "complete": int((req & case["valid"][path].astype(bool)).sum()),
                "corrections": gains,
                "losses": losses,
                "correct": final,
                "accuracy_pct": 100 * float(final / n),
                "gain_pp": 100 * float((gains - losses) / n),
                "correct_if_all_requested": int((second & eligible).sum()),
                "n_complete_all": int((case["valid"][path].astype(bool) & eligible).sum()),
            }
        out[name] = {
            "n": int(n),
            "requests": int(req.sum()),
            "correct_first": int(correct_first),
            "first_accuracy_pct": 100 * float(correct_first / n),
            "paths": cand,
        }
    return out


def verify_draws(case_name, case, matrix, report, full):
    order = case["order"]
    rank = np.empty_like(order)
    rank[order] = np.arange(N)
    valid = case["common"]
    effects = matrix.T.astype(int)

    def measure(indices):
        selected = indices[np.argpartition(rank[indices], K - 1)[:K]]
        result = []
        for pool, req in ((indices, selected), (indices[valid[indices]], selected[valid[selected]])):
            directed = 100 * effects[:, req].sum(axis=1) / len(pool)
            uniform = 100 * effects[:, pool].sum(axis=1) * len(req) / len(pool) ** 2
            result.extend([*directed, *uniform, *(directed - uniform)])
        return result

    keys = report["draw_columns"]
    np.testing.assert_allclose(
        measure(np.arange(N)), [report["stats"][k]["estimate"] for k in keys], atol=2e-13, rtol=0
    )
    if not full:
        return
    for design, seed in (("within_class", 2026113001), ("whole_class", 2026113002)):
        rng = np.random.default_rng(seed)
        saved = np.load(OUT / f"{case_name}_{design}.npy", allow_pickle=False)
        assert saved.shape == (2000, len(keys))
        for i, expected in enumerate(saved):
            if design == "within_class":
                indices = (np.arange(900)[:, None] * 40 + rng.integers(40, size=(900, 40))).ravel()
            else:
                indices = (rng.integers(900, size=(900, 1)) * 40 + np.arange(40)).ravel()
            np.testing.assert_allclose(measure(indices), expected, atol=2e-13, rtol=0)
        limits = np.percentile(saved, [2.5, 97.5], axis=0)
        for j, k in enumerate(keys):
            np.testing.assert_allclose(limits[:, j], report["stats"][k][design + "_ci95"], atol=2e-13, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logits", type=Path, help="Extracted reference-continuation-logits.zip")
    parser.add_argument(
        "--histogram-logits",
        type=Path,
        help="Extracted histogram-square-budget-logits.zip for the hash-crop bridge",
    )
    parser.add_argument("--points-only", action="store_true", help="Skip the paired bootstrap replay")
    args = parser.parse_args()
    fact = json.loads((OUT / "comparison.json").read_text())
    provenance = json.loads((HERE / "provenance.json").read_text())
    assert digest(HERE / "PROTOCOL.md") == fact["protocol_sha256"] == provenance["protocol_sha256"]
    assert digest(ROOT / "data/source_index.csv") == provenance["source_index_sha256"]
    ids, labels = cohort()
    windows = {}
    if args.logits:
        for mode in ("first", "continue", "hash_continue", "horizontal", "square"):
            windows[mode] = align(verify_window(args.logits, mode), ids, labels)
    if args.histogram_logits:
        for condition, name in (("vertical", "hash_vertical"), ("variant5", "hash_square")):
            windows[name] = verify_bridge(args.histogram_logits, condition, ids, labels)
    masks = {}
    for name in ("prefix", "original_mask"):
        case = load_case(name, ids, labels, windows)
        masks[name] = case["request"]
        report = fact[name]
        cols, matrix = measures(case)
        keys = [
            s + "." + a + "." + c
            for s in ("all", "common_complete")
            for a in ("directed", "uniform", "interaction")
            for c in cols
        ]
        assert report["draw_columns"] == keys
        assert cases_summary(case) == report["counts"]
        verify_draws(name, case, matrix, report, not args.points_only)
        if name == "prefix":
            paired = paired_outcomes(case)
            assert paired == json.loads((OUT / "paired_outcomes.json").read_text())
            print(json.dumps(paired, indent=2))
        print(name, report["stats"]["all.directed.square_minus_continue"])
    assert int((masks["prefix"] & masks["original_mask"]).sum()) == fact["request_overlap"]
    print(
        "Verified both cohorts, request masks and policy counts."
        if args.points_only
        else "Verified both first-window conventions, all policy counts and 4,000 paired draws per convention."
    )


if __name__ == "__main__":
    main()
