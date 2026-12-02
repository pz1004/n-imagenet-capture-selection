"""Regenerate and verify the statistical analyses using only the public release tables."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare_results(output):
    published = HERE / "results"
    count = 0
    for reference in sorted(published.iterdir()):
        if reference.suffix not in (".csv", ".npz"):
            continue
        new = output / reference.name
        if reference.suffix == ".csv":
            pd.testing.assert_frame_equal(
                pd.read_csv(new),
                pd.read_csv(reference),
                check_exact=False,
                atol=1e-9,
                rtol=1e-9,
            )
        else:
            with (
                np.load(new, allow_pickle=False) as actual,
                np.load(reference, allow_pickle=False) as expected,
            ):
                assert set(actual.files) == set(expected.files)
                for k in expected.files:
                    if np.issubdtype(expected[k].dtype, np.inexact):
                        np.testing.assert_allclose(
                            actual[k], expected[k], atol=1e-9, rtol=1e-9
                        )
                    else:
                        np.testing.assert_array_equal(actual[k], expected[k])
        count += 1
    return count


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--repo",
        required=True,
        type=Path,
        help="Checkout of the public n-imagenet-capture-selection repository.",
    )
    cli.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Directory for the regenerated numerical outputs.",
    )
    cfg = cli.parse_args()
    repo = cfg.repo.resolve()
    dest = cfg.output.resolve()
    if dest == HERE / "results":
        cli.error(
            "Use a separate output directory so published comparison files remain available."
        )
    pinned = json.loads((HERE / "input_manifest.json").read_text())
    for name, expected in pinned.items():
        actual = repo / name
        if not actual.is_file():
            cli.error("Missing release input: " + name)
        if digest(actual) != expected:
            cli.error("Input does not match the release SHA-256: " + name)
    print(f"Validated {len(pinned)} public input hashes.", flush=True)
    dest.mkdir(exist_ok=True, parents=True)
    os.environ["NIMAGENET_REPLAY_REPO"] = str(repo)
    os.environ["NIMAGENET_REPLAY_OUTPUT"] = str(dest)
    for name in ("analyze", "precision", "verify"):
        runpy.run_path(str(HERE / (name + ".py")), run_name="__main__")
    n = compare_results(dest)
    receipt = {
        "public_inputs_verified": len(pinned),
        "published_numerical_files_reproduced": n,
        "absolute_tolerance": 1e-9,
        "relative_tolerance": 1e-9,
        "inputs_sha256": digest(HERE / "input_manifest.json"),
        "source_sha256": {
            name: digest(HERE / name)
            for name in ("replay.py", "analyze.py", "precision.py", "verify.py")
        },
    }
    (dest / "public_replay_check.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Matched every value in {n} published numerical files.", flush=True)


if __name__ == "__main__":
    main()
