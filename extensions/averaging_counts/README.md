# How averaging changes correctness

On each of 36,000 held-out photographs, the classifier first observed a vertical or horizontal block. The follow-up was either the next block of the same recording, the 6-mm-diagonal square prefix after a vertical start, or the vertical prefix after a horizontal start. We compare replacing the first prediction with the follow-up prediction against averaging the two class-probability vectors. An incomplete follow-up retains the first prediction under both rules.

[The counts](results/averaging_counts.csv) cover three classifiers, two starts, two follow-ups per start and two request policies. Directed requests select the 10,800 lowest-confidence first predictions separately for each classifier and start. The random column weights each complete pair by 0.30, its probability of inclusion at the same quota.

| CSV field | First block | Replacement | Averaging |
|---|---|---|---|
| `error_kept` | Wrong | Correct | Wrong |
| `correct_protected` | Correct | Wrong | Correct |
| `averaging_only_rescue` | Wrong | Wrong | Correct |
| `averaging_only_loss` | Correct | Correct | Wrong |

The change in cohort accuracy (percentage points) equals protected predictions plus averaging-only rescues, minus kept errors and averaging-only losses, divided by 360. With random requests after a horizontal start, averaging lowered the gain of a vertical follow-up over continuation from 4.43 to 3.75 points for R34-Hist and from 4.67 to 3.64 for CNX-DiST. For both classifiers, averaging improved horizontal continuation more than it improved the vertical follow-up.

## Reproduce the counts

Run from the repository root with Python 3 and NumPy. The three per-photograph decision files and the full-cohort estimates are in [the starting-trajectory results](../budget_starts/results). The count check compares all 24 category totals with changes in accuracy and verifies 120 point estimates.

```sh
python extensions/averaging_counts/count_decisions.py \
  --input extensions/budget_starts/results --output reproduced/averaging-counts
diff -u extensions/averaging_counts/results/averaging_counts.csv reproduced/averaging-counts/averaging_counts.csv
```

## Verify bootstrap draws

For a direct check, extract the [v1.10.0 results archive](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.10.0/capture-selection-results-v1.10.0.zip) into the repository root. It supplies the six original bootstrap arrays in the starting-trajectory results directory. On Linux with a C++17 compiler, the following command reranks each request list within each replicate, checks the [original array digests](results/draw_sha256.json) and independently reconstructs 480,000 full-cohort accuracy and contrast values from the per-photograph count categories. Digests cover the contiguous array contents in little-endian float64 order.

```sh
python extensions/averaging_counts/verify_draws.py \
  --input extensions/budget_starts/results --replay extensions/budget_starts \
  --draws extensions/budget_starts/results --output reproduced/averaging-counts
diff -u extensions/averaging_counts/results/bootstrap_verification.json reproduced/averaging-counts/bootstrap_verification.json
```

To regenerate all six arrays from per-photograph decisions, run the command below. Set the verifier’s `--draws` argument to `reproduced/starting-trajectory` to compare those arrays with the original digests.

```sh
python extensions/budget_starts/replay.py --output reproduced/starting-trajectory --bootstrap
```
