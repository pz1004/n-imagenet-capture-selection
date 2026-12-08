"""Additional 10,000-draw Monte Carlo precision check of the frozen P1/P2 tests."""

import numpy as np
from analyze import OUT, ROOT, MODELS, weights, write_csv, ci
import importlib.util

spec = importlib.util.spec_from_file_location(
    "archived", ROOT / "budget_inference/analyze.py"
)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
w = weights(10000)
r1 = []
r2 = []
saved = {}
for k, m in enumerate(MODELS.values()):
    d = a.Decisions(k)
    cls = np.repeat(np.arange(900), 40)
    delta = (d.choice[:, 2].astype(np.int8) - d.choice[:, 0]).T
    raw = d.order
    # Any draw with too few selected rows in the first reference band falls back to the full ranking.
    p = np.r_[delta[raw[:10800]].sum(0) / 360, delta.sum(0) * 0.3 / 360]
    counts = delta.reshape(900, 40, 2).sum(1)
    out = np.empty((len(w), 4))
    for start in range(0, len(w), 32):
        ww = w[start : start + 32]
        span = raw[:15000]
        v = ww[:, cls[span]]
        if (v.sum(1) < 10800).any():
            span = raw
            v = ww[:, cls[span]]
        end = np.cumsum(v, axis=1, dtype=np.int32)
        q = np.minimum(v, np.maximum(0, 10800 - end + v))
        assert np.all(q.sum(1) == 10800)
        out[start : start + len(ww), :2] = q @ delta[span] / 360
        out[start : start + len(ww), 2:] = ww @ counts * 0.3 / 360
    with np.load(ROOT / f"budget_inference/results/{m}_curves.npz") as arc:
        vals = arc["whole_class"][:, :, :, :, 30]
        check = np.column_stack([vals[:, j, i, 1] for i in range(2) for j in range(2)])
        np.testing.assert_allclose(out[:2000], check, atol=1e-13)
    for j, rule in enumerate(("replacement", "averaging")):
        x = out[:, j]
        theta = p[j]
        lo, hi = ci(x)
        below = a.monte_p(x - theta, theta + 1, "lower")
        above = a.monte_p(x - theta, theta - 1, "upper")
        r1.append(
            dict(
                family="P1",
                model=m,
                rule=rule,
                point=theta,
                draws=len(w),
                raw_p=max(below, above),
                whole_lo=lo,
                whole_hi=hi,
            )
        )
    z = (out[:, 0] - out[:, 2]) - (out[:, 1] - out[:, 3])
    pt = (p[0] - p[2]) - (p[1] - p[3])
    lo, hi = ci(z)
    r2.append(
        dict(
            family="P2",
            model=m,
            rule="interaction",
            point=pt,
            draws=len(w),
            raw_p=a.monte_p(z - pt, pt, "absolute"),
            whole_lo=lo,
            whole_hi=hi,
        )
    )
    saved[m] = out
for group in (r1, r2):
    for row, h in zip(group, a.holm([x["raw_p"] for x in group])):
        row["holm_p"] = h
        row["raw_exceedances"] = round(row["raw_p"] * (1 + len(w))) - 1
write_csv("mc_precision_10000", r1 + r2)
np.savez_compressed(
    OUT / "mc_precision_10000.npz",
    seed=2026113002,
    metrics=[
        "directed_replacement",
        "directed_averaging",
        "random_replacement",
        "random_averaging",
    ],
    **saved,
)
