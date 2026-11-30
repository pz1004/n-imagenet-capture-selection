"""Verify the four optional logit assets against their inference receipts and extracted decisions."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_block(model, split, action):
    stage = HERE / "predictions" / model / split / action
    receipt = json.loads((stage / "receipt.json").read_text())
    legacy = (model, split) == ("convnext", "test")
    csv_file = stage / ("predictions.csv" if legacy else "predictions.csv.gz")
    assert digest(csv_file) == receipt["files"][csv_file.name]
    opener = open if legacy else gzip.open
    with opener(csv_file, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == (36000 if split == "test" else 4500) == receipt["n"]
    assert len({r["source_id"] for r in rows}) == len(rows)
    use = np.array([bool(int(r["evaluated"])) for r in rows])
    names = ("logits.npy",) if legacy else tuple(f"logits_s{s}.npy" for s in range(6 if model == "histogram" else 1))
    for seed, filename in enumerate(names):
        file = stage / filename
        assert digest(file) == receipt["files"][filename], file
        z = np.load(file, mmap_mode="r", allow_pickle=False)
        assert z.shape == (len(rows), 1000) and z.dtype == np.float32
        for begin in range(0, len(rows), 256):
            keep = use[begin:begin+256]
            scores = z[begin:begin+256]
            assert np.isfinite(scores[keep]).all() and np.isnan(scores[~keep]).all()
            selected = rows[begin:begin+256]
            kclass = "prediction" if legacy else f"s{seed}_class"
            kmsp = "msp" if legacy else f"s{seed}_msp"
            pred = np.array([int(row[kclass]) for row in selected])
            np.testing.assert_array_equal(pred[keep], scores[keep].argmax(1))
            assert np.all(pred[~keep] == -1)
            raw = scores[keep].astype(np.float64)
            p = 1.0 / np.exp(raw - raw.max(1, keepdims=True)).sum(1)
            expected = [float(row[kmsp]) for row, good in zip(selected,keep) if good]
            np.testing.assert_allclose(p, expected, rtol=2e-12, atol=3e-15)
    print(f"{model}/{split}/{action}: {len(rows)} sources, {use.sum()} classified per state")


if __name__ == "__main__":
    for model in ("histogram", "convnext"):
        for split in ("policy", "test"):
            for action in ("first", "continue", "horizontal", "square"):
                verify_block(model, split, action)
