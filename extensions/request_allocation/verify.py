"""Verify the directed-versus-uniform contrast from per-source terminal decisions."""
from pathlib import Path
import argparse
import csv
import gzip
from hashlib import sha256
import json
import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RELEASE = HERE.parent / "adapted_continuation"
AUDITED = [0,4,99,247,496,1000,1026,1677,1980,1999]
ATOL = 5e-11

def check_close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=ATOL)

def full_decisions(table):
    """Count gains from published decisions without fitting or simulated requests."""
    with gzip.open(RELEASE / "results/decisions.csv.gz", "rt") as f:
        rows = csv.DictReader(f)
        estimates = []
        for state in range(6):
            data = []
            for idx in range(36000):
                row = next(rows)
                assert int(row["seed"]) == state
                assert row["source_id"] == table["test_ids"][idx]
                y = row["label"]
                assert int(y) == table["test_labels"][idx]
                g = int(row["request"])
                h = row["horizontal_terminal"]
                c = row["continue_terminal"]
                if not int(row["horizontal_eligible"]):
                    assert h == row["first_class"]
                if not int(row["continue_eligible"]):
                    assert c == row["first_class"]
                h_direct = row["horizontal_policy"]
                c_direct = row["continue_policy"]
                assert h_direct == (h if g else row["first_class"])
                assert c_direct == (c if g else row["first_class"])
                data.append([g, int(h_direct == y)-int(c_direct == y), int(h == y)-int(c == y)])
            g, selected_difference, terminal_difference = np.array(data).T
            directed = selected_difference.mean()
            uniform = g.mean() * terminal_difference.mean()
            residual = np.mean((g-g.mean()) * terminal_difference)
            check_close(residual, directed-uniform)
            estimates.append([100*directed,100*uniform,100*residual])
        assert next(rows, None) is None
    return np.vstack([estimates, np.mean(estimates[1:],axis=0)])

def check_split(table):
    with (ROOT / "data/source_index.csv").open() as f:
        source_rows = [row for row in csv.DictReader(f) if row["cohort"] == "full"]
    for name in ["policy","test"]:
        split_name = "test" if name=="test" else "calibration"
        rows = sorted((r for r in source_rows if r["split"]==split_name),
                      key=lambda r:(int(r["label"]),sha256(("split/"+r["source_id"]).encode()).digest()[:8]))
        if name=="policy": rows = [r for i,r in enumerate(rows) if i%10>=5]
        assert [r["source_id"] for r in rows] == table[name+"_ids"].tolist()
        np.testing.assert_array_equal([int(r["label"]) for r in rows], table[name+"_labels"])
        lab = table[name+"_labels"].reshape(900,-1)
        assert (lab == lab[:,:1]).all()
        assert np.all(np.diff(lab[:,0]) > 0)
    assert not set(table["test_ids"]) & set(table["policy_ids"])
    np.testing.assert_array_equal(table["test_labels"].reshape(900,40)[:,0], table["policy_labels"].reshape(900,5)[:,0])

def refit_first_rule(x, first_y, other_y, complete):
    use = complete & (first_y != other_y)
    vals = x[use]
    labels = first_y[use].astype(float)
    center = np.mean(vals)
    spread = np.std(vals)
    design = np.column_stack((np.ones(labels.size), (vals - center) / spread))
    def risk(b):
        eta = design @ b
        loss = np.sum(np.logaddexp(0., eta) - labels*eta) + 0.5*b[1]**2
        grad = design.T @ (expit(eta) - labels) + [0., b[1]]
        return loss, grad
    fitted = minimize(risk, np.zeros(2), jac=True, method="BFGS", options={"gtol":1e-8})
    assert np.linalg.norm(risk(fitted.x)[1]) < 1e-4
    return lambda t: fitted.x[0] + fitted.x[1] * ((t-center)/spread) >= 0

def refitted_contrasts(table, src_cal, src_test):
    """Rebuild both policies on expanded samples with BFGS and explicit labels."""
    vals = []
    for seed in range(6):
        sy = table["test_labels"][src_test]
        cy = table["policy_labels"][src_cal]
        v_class = table["test_class"][seed,0,src_test]
        cv = table["policy_class"][seed,0,src_cal]
        scores = table["test_msp"][seed,0,src_test]
        cs = table["policy_msp"][seed,0,src_cal]
        threshold = sorted(cs)[math.ceil(.30*(len(cs)-1))]
        ask = scores < threshold
        frac = ask.sum()/len(src_test)
        acc_dir,acc_uniform=[],[]
        for arm in (1,2):
            keep = refit_first_rule(cs - table["policy_msp"][seed,arm,src_cal],
                                    cv == cy, table["policy_class"][seed,arm,src_cal] == cy, table["policy_eligible"][arm,src_cal])
            use_second = table["test_eligible"][arm,src_test] & ~keep(scores-table["test_msp"][seed,arm,src_test])
            final = np.where(use_second, table["test_class"][seed,arm,src_test], v_class)
            acc_dir.append(np.mean(np.where(ask,final,v_class)==sy))
            acc_uniform.append(frac*np.mean(final==sy)+(1.-frac)*np.mean(v_class==sy))
        direct = 100*(acc_dir[1]-acc_dir[0])
        uniform = 100*(acc_uniform[1]-acc_uniform[0])
        vals.append([direct,uniform,direct-uniform])
    return np.vstack((vals, np.mean(vals[1:],axis=0)))

def indices(idx, design):
    start = (idx//25)*25
    rng = np.random.default_rng(np.random.SeedSequence([20261128, int(design=="class"),start]))
    for _ in range(idx-start+1):
        if design=="within":
            classes = np.arange(900)[:,None]
            ci=(classes*5+rng.integers(0,5,size=(900,5))).ravel()
            ti=(classes*40+rng.integers(0,40,size=(900,40))).ravel()
        else:
            classes=rng.integers(0,900,size=(900,1))
            ci=(classes*5+np.arange(5)).ravel()
            ti=(classes*40+np.arange(40)).ravel()
    return ci, ti

def verify(results, receipt_path):
    with np.load(RELEASE / "inputs/scores.npz", allow_pickle=False) as archive:
        table = dict(archive)
    check_split(table)
    points = full_decisions(table)
    check_close(points, refitted_contrasts(table, np.arange(4500), np.arange(36000)))
    saved = json.loads((results / "allocation.json").read_text())
    original = json.loads((RELEASE / "results/paired.json").read_text())
    directed = original["metrics"].index("cutoff_horizontal_minus_continue")
    assert saved["states"] == original["states"][:7]
    assert saved["metrics"] == ["directed_pp", "random_expected_pp", "directed_minus_random_pp"]
    assert saved["draws_per_design"] == 2000
    for i,state in enumerate(saved["states"]):
        published = saved["estimates"][state]["point"]
        check_close(points[i], [published[metric] for metric in saved["metrics"]])

    errors = {}
    for design in ("within", "class"):
        sampled = np.load(results / f"bootstrap_{design}.npy")
        assert sampled.shape == (2000,7,3)
        archive = np.load(RELEASE / f"results/bootstrap_{design}.npy")
        check_close(sampled[:,:,0], archive[:,:7,directed])
        check_close(sampled[:,:,2], sampled[:,:,0]-sampled[:,:,1])
        check_close(sampled[:,6], sampled[:,1:6].mean(axis=1))
        refitted = np.stack([refitted_contrasts(table, *indices(index, design)) for index in AUDITED])
        check_close(sampled[AUDITED], refitted)
        errors[design] = float(abs(sampled[AUDITED]-refitted).max())
        quantiles = np.quantile(sampled,[.025,.975],axis=0)
        for i,state in enumerate(saved["states"]):
            for j,metric in enumerate(saved["metrics"]):
                np.testing.assert_equal(quantiles[:,i,j],saved["estimates"][state][design][metric])
    files = [results / "allocation.json", results / "bootstrap_within.npy", results / "bootstrap_class.npy"]
    receipt = {
        "archived_source_by_state_decisions_checked":216000,
        "policy_calibration_sources_checked_against_manifest":4500,
        "evaluation_sources_checked_against_manifest":36000,
        "test_source_pairing_across_seeds_verified":True,
        "source_level_refit_method":"SciPy BFGS, calibration cutoffs by sorted order statistic, explicit resampled test observations",
        "independently_refitted_draw_indices_per_design":AUDITED,
        "max_absolute_disagreement_pp_against_refits":errors,
        "previously_published_directed_contrasts_rechecked_for_each_design":2000,
        "reported_point_entries_checked":21,
        "reported_interval_endpoints_reconstructed":84,
        "incomplete_request_class_fallback_checked":True,
        "verified_files_sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in files},
        "verification_script_sha256":sha256(Path(__file__).read_bytes()).hexdigest()
    }
    if receipt_path is not None:
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("Verified 216,000 source-by-state decisions, 20 independent bootstrap refits and all interval endpoints.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results",
                        help="Directory containing allocation.json and both sets of draws")
    parser.add_argument("--receipt", type=Path, help="Save a verification receipt")
    args = parser.parse_args()
    verify(args.results, args.receipt)
