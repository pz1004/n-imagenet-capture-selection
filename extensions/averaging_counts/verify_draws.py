"""Verify the averaging count identity in replicate-specific request lists."""
import argparse
import importlib.util
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from count_decisions import CATEGORIES, FOLLOW_UPS, MODELS, column, read_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Directory containing the per-photograph decision CSVs.")
    p.add_argument("--replay", type=Path, required=True, help="Directory of budget_starts/replay.py and rank.cpp.")
    p.add_argument("--draws", type=Path, required=True, help="Directory containing the six .npy arrays written by replay.py --bootstrap.")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location("budget_replay", args.replay / "replay.py")
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    expected = json.loads((Path(__file__).resolve().parent / "results/draw_sha256.json").read_text())
    checked = 0
    with TemporaryDirectory() as tmp:
        replay.library(Path(tmp))
        for slug in MODELS:
            inputs = replay.inputs(args.input, slug)
            rows = read_rows(args.input / f"decisions_{slug}.csv.gz")
            y = column(rows, "label")
            for si, (start, other) in enumerate(FOLLOW_UPS.items()):
                _, _, base, gains = inputs[si]
                f = base.astype(bool)
                for follow in (start, other):
                    fi = replay.STARTS.index(follow)
                    tag = start + "_" + follow + "_"
                    r = column(rows, tag + "replacement") == y
                    a = column(rows, tag + "averaging") == y
                    kept = (~f & r & ~a).astype(np.int8)
                    protected = (f & ~r & a).astype(np.int8)
                    rescue = (~f & ~r & a).astype(np.int8)
                    loss = (f & r & ~a).astype(np.int8)
                    gain_from_counts = gains[:, fi] + protected + rescue - kept - loss
                    np.testing.assert_array_equal(gain_from_counts, gains[:, 3 + fi])
                    gains[:, 3 + fi] = gain_from_counts
            for d, design in enumerate(replay.DESIGNS):
                name = f"{design}_{slug}.npy"
                ref = np.load(args.draws / name, mmap_mode="r")
                assert ref.shape == (2000, 3, 3, 2, 3, 5)
                digest = hashlib.sha256(np.ascontiguousarray(ref, dtype="<f8")).hexdigest()
                if digest != expected[name]:
                    raise ValueError(f"Bootstrap array differs from the released checksum: {name}")
                rng = np.random.default_rng(2026113001 + d)
                for offset in range(0, len(ref), 25):
                    batch = []
                    for _ in range(25):
                        if design == "whole_class":
                            w = np.repeat(np.bincount(rng.integers(900, size=900), minlength=900), 40)
                        else:
                            ix = (np.arange(900)[:, None] * 40 + rng.integers(40, size=(900, 40))).ravel()
                            w = np.bincount(ix, minlength=36000)
                        batch.append(w)
                    weights = np.array(batch, np.uint16)
                    for si, (start, other) in enumerate(FOLLOW_UPS.items()):
                        _, directed, random = replay.kernel(weights, *inputs[si])
                        dd = directed - directed[:, :, :, si:si + 1]
                        rd = random - random[:, :, :, si:si + 1]
                        all_values = np.stack([directed, dd, dd - rd, random, rd], axis=-1)
                        for follow in (start, other):
                            fi = replay.STARTS.index(follow)
                            values = all_values[:, 0, :, fi, :]
                            np.testing.assert_array_equal(values, ref[offset:offset+25, 0, si, :, fi, :])
                            checked += values.size
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = {"classifiers": len(MODELS), "draws_per_design_and_classifier": 2000,
               "bootstrap_designs": list(replay.DESIGNS), "category_order": list(CATEGORIES),
               "archived_full_cohort_accuracy_and_contrast_draw_values_reproduced_exactly": checked}
    (args.output / "bootstrap_verification.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
