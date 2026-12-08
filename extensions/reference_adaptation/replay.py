"""Rebuild paired estimates and intervals and check them against the release on a CPU."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import analyze_paired as analysis
from standalone_table import replay as check_standalone

HERE = Path(__file__).resolve().parent
EXTENSIONS = HERE.parent


def verify_output(out, expected):
    for name in ("paired.json", "point_estimates.json", "axes.json", "test_counts.json", "policy_counts.json"):
        if json.loads((out / name).read_text()) != json.loads((expected / name).read_text()):
            raise ValueError(f"Released and rebuilt {name} differ")
    for name in analysis.DESIGNS:
        np.testing.assert_array_equal(np.load(out / (name + ".npy")), np.load(expected / (name + ".npy")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the two CPU replays")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = HERE / "inputs/split_manifest.csv"
    for convnext in (False, True):
        model = "convnext" if convnext else "histogram"
        expected = HERE / "results" / model
        out = args.output / model
        out.mkdir()
        shutil.copyfile(expected / "forecast_seal.json", out / "forecast_seal.json")
        options = SimpleNamespace(
            inputs=HERE / "predictions" / model,
            manifest=manifest,
            old_hist=EXTENSIONS / "reference_continuation",
            old_convnext=EXTENSIONS / "convnext_continuation",
            results=out,
        )
        analysis.run(options, convnext=convnext)
        verify_output(out, expected)
    check_standalone(HERE / "results/histogram")
    print("Verified all numerical contrasts, forecast errors, conditional counts and paired intervals.")


if __name__ == "__main__":
    main()
