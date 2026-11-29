"""Paired targeting effect on horizontal minus continued-vertical policy accuracy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from extensions.adapted_continuation import replay

STATES = ["released", *(f"seed{i}" for i in range(1, 6)), "mean"]
METRICS = ["directed_pp", "random_expected_pp", "directed_minus_random_pp"]
DRAWS = 2000
BLOCK = 25
NCLASS, NCAL, NTEST = 900, 5, 40
# Keep the reference replay, source validation and score predictions coupled.
REFERENCE_FILES = {
    "analysis/acquisition_inputs.py": "0f26499816cf53dbb3e479d3038868aabaeb95b9235be509a304e7e3a465e9bb",
    "analysis/capture_policies.py": "16cb3d0ff90262ed21a5081ef3c58c418b74dec6a8c7d56a9a5d0deb4f4379b1",
    "extensions/adapted_continuation/replay.py": "19dac219b632e10e0412c13dc0848a2fe9d790ac0873af07fac6174cbdf13bdf",
    "extensions/adapted_continuation/inputs/scores.npz": "b7d8b005d98e10e01bbb6af58a569d28545fc2d0a6f8f77cb4b07825e7b0ce31",
}
# Each worker reads the same immutable calibration and test measurements.
policy_inputs = None


def set_worker_inputs(inputs):
    global policy_inputs
    policy_inputs = inputs


def contrasts(calibration, test_weights):
    arms, _, _, cal_scores, test_scores, _ = policy_inputs
    n = test_weights.sum()
    state_rows = []
    for state in range(6):
        cutoff = np.quantile(cal_scores[state][calibration], .30, method="higher")
        request = test_scores[state] < cutoff
        rate = test_weights[request].sum() / n
        # A requested arm can change correctness only when it completes and the
        # two individual predictions differ in correctness. Other terms are zero.
        terminal_difference = np.zeros(len(request), dtype=np.int8)
        for arm_index, sign in ((1, -1), (2, 1)):
            arm = arms[state, arm_index]
            rows = arm.ix
            fitted = replay.fit(arm, calibration)
            uses_second = ~replay.choose_vertical(arm.td[rows], fitted)
            terminal_difference[rows] += sign * uses_second * arm.diff[rows]
        directed = 100 * np.dot(test_weights * request, terminal_difference) / n
        random_expected = 100 * rate * np.dot(test_weights, terminal_difference) / n
        state_rows.append((directed, random_expected, directed - random_expected))
    state_rows = np.asarray(state_rows)
    return np.vstack((state_rows, state_rows[1:].mean(axis=0)))


def bootstrap_block(job):
    design, start = job
    # Replicate the published directed-policy resamples for draw-by-draw checks.
    rng = np.random.default_rng(np.random.SeedSequence([20261128, int(design == "class"), start]))
    classes = np.arange(NCLASS)[:, None]
    samples = []
    for _ in range(BLOCK):
        if design == "within":
            calibration = (NCAL * classes + rng.integers(NCAL, size=(NCLASS, NCAL))).ravel()
            test = (NTEST * classes + rng.integers(NTEST, size=(NCLASS, NTEST))).ravel()
            weights = np.bincount(test, minlength=NCLASS * NTEST)
        else:
            selected_classes = rng.integers(NCLASS, size=NCLASS)
            calibration = (NCAL * selected_classes[:, None] + np.arange(NCAL)).ravel()
            weights = np.repeat(np.bincount(selected_classes, minlength=NCLASS), NTEST)
        samples.append(contrasts(calibration, weights))
    return design, np.stack(samples)


def run(output, workers):
    global policy_inputs
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    for name, digest in REFERENCE_FILES.items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected release file: {name}")
    extension = HERE.parent / "adapted_continuation"
    ids, labels, classes, scores, eligible = replay.load()
    if len(set(ids)) != NCLASS * (NCAL + NTEST):
        raise ValueError("Unexpected number of distinct source IDs")
    cal_labels = labels[:NCLASS * NCAL].reshape(NCLASS, NCAL)
    test_labels = labels[NCLASS * NCAL:].reshape(NCLASS, NTEST)
    if (not np.all(cal_labels == test_labels[:, :1]) or not np.all(test_labels == cal_labels[:, :1])
            or len(np.unique(cal_labels)) != NCLASS):
        raise ValueError("Calibration and test blocks are not aligned by class")
    policy_inputs = replay.arrays(labels, classes, scores, eligible)
    point = contrasts(np.arange(NCLASS * NCAL), np.ones(NCLASS * NTEST, dtype=int))
    archive = extension / "results"
    by_seed = json.loads((archive / "by_seed.json").read_text())
    for i, (directed, uniform, _) in enumerate(point[:6]):
        gate = by_seed[str(i)]["gate"]["cutoff"]
        arms = gate["arms"]
        np.testing.assert_allclose([directed, uniform], [
            gate["horizontal_minus_continue"],
            arms["horizontal"]["random_expected_pct"] - arms["continue"]["random_expected_pct"],
        ], atol=1e-12, rtol=0)
    print("Point estimates (released and adapted mean):", point[[0, 6]], flush=True)
    jobs = [(design, start) for design in ("within", "class") for start in range(0, DRAWS, BLOCK)]
    blocks = {"within": [], "class": []}
    start_method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context(start_method),
        initializer=set_worker_inputs, initargs=(policy_inputs,),
    ) as executor:
        for design, block in executor.map(bootstrap_block, jobs):
            blocks[design].append(block)
            if len(blocks[design]) % 20 == 0:
                print(design, len(blocks[design]) * BLOCK, flush=True)
    old_metrics = json.loads((archive / "paired.json").read_text())["metrics"]
    directed_index = old_metrics.index("cutoff_horizontal_minus_continue")
    summary = {state: {"point": dict(zip(METRICS, values.tolist()))} for state, values in zip(STATES, point)}
    max_diffs = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "computed"
        staged.mkdir()
        for design, pieces in blocks.items():
            values = np.concatenate(pieces)
            if values.shape != (DRAWS, len(STATES), len(METRICS)) or not np.isfinite(values).all():
                raise ValueError(f"Invalid draw shape/values for {design}")
            old = np.load(archive / f"bootstrap_{design}.npy")[:, :len(STATES), directed_index]
            np.testing.assert_allclose(values[:, :, 0], old, atol=1e-12, rtol=0)
            max_diffs[design] = float(np.max(np.abs(values[:, :, 0] - old)))
            bounds = np.quantile(values, [.025, .975], axis=0)
            for i, state in enumerate(STATES):
                summary[state][design] = dict(zip(METRICS, bounds[:, i, :].T.tolist()))
            np.save(staged / f"bootstrap_{design}.npy", values)
        results = {"states": STATES, "metrics": METRICS, "draws_per_design": DRAWS,
                   "policy_calibration_sources": NCLASS * NCAL, "test_sources": NCLASS * NTEST,
                   "classes": NCLASS, "release": "v1.3.0", "source_sha256": REFERENCE_FILES,
                   "max_absolute_error_vs_published_directed_draws_pp": max_diffs,
                   "python": platform.python_version(), "numpy": np.__version__, "estimates": summary}
        (staged / "allocation.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        staged.rename(output)
    for state in ("released", "mean"):
        print(state, json.dumps(summary[state]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    if args.workers < 1:
        cli.error("--workers must be positive")
    run(args.output.resolve(), args.workers)
