"""Recover minus-stopping intervals and validate budget switching counts independently."""
import argparse
from pathlib import Path

import numpy as np
import analyze as src


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-root", type=Path)
    p.add_argument("--output", type=Path, default=src.HERE / "results")
    cfg = p.parse_args()
    src.configure(cfg.input_root, cfg.output)
    records = []
    max_curve_error = 0.
    max_accounting_error = 0.
    for i, label in enumerate(src.STATES):
        data = src.Decisions(i)
        gain = data.choice.astype(np.int8) - data.first
        rank = data.order
        with np.load(cfg.output / f"{label}_curves.npz") as f:
            curve = f["point"]
            for pct in range(101):
                members = rank[:360*pct]
                actual = np.sum(gain[:,:,members], axis=-1)/360.
                exp = pct/100 * gain.sum(axis=-1)/360.
                for j, x in enumerate((actual,exp)):
                    err = (x[:,1:] - x[:,:1]) - curve[:,j,:,pct]
                    max_curve_error = max(max_curve_error, float(np.abs(err).max()))
                    assert np.allclose(err, 0, rtol=0, atol=5e-12)
        directions = []
        for des_idx, des in enumerate(("point",*src.DESIGNS)):
            rng = np.random.default_rng(2026113000 + des_idx)
            result = []
            for _ in range(1 if des_idx == 0 else src.B):
                w = np.ones(src.N, np.int32) if des == "point" else src.replicate_weights(des, rng)
                q = np.minimum(w[rank],np.maximum(0,10800-np.cumsum(w[rank])+w[rank]))
                assert q.sum() == 10800
                result.append(gain[:,:,rank] @ q / 360.)
            arr = np.asarray(result)
            directions.append(arr[0] if des == "point" else np.percentile(arr,[2.5,97.5],axis=0))
        for j,rule in enumerate(src.RULES):
            for k,action in enumerate(src.ACTIONS):
                v = directions[0][j,k]
                measures = [r for r in src.read(cfg.output / "mechanism.csv")
                            if (r["model"],r["rule"],r["allocation"],r["path"]) == (label,rule,"directed",action)]
                assert len(measures) == 1
                m = measures[0]
                discrepancy = abs(v - (float(m["corrections"]) - float(m["losses"]))/360)
                max_accounting_error = max(max_accounting_error,discrepancy)
                assert discrepancy < 1e-12
                records.append(dict(model=label,rule=rule,path=action,estimate=v,within_lo=directions[1][0,j,k],
                                    within_hi=directions[1][1,j,k],whole_lo=directions[2][0,j,k],whole_hi=directions[2][1,j,k]))
    src.write_csv(cfg.output / "minus_stopping.csv", records)
    src.write_json(cfg.output / "independent_grid_check.json",
                   {"point_grid_entries":3*2*2*2*101,"maximum_abs_grid_error_pp":max_curve_error,
                    "maximum_abs_corrected_minus_lost_error_pp":max_accounting_error})


if __name__ == "__main__":
    main()
