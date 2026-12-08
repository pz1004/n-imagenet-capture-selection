# Follow-up value across request budgets

For 36,000 previously examined test photographs, this analysis compares a reference horizontal or 6-mm-square prefix with the next 30,000 vertical events. Both arms spend the same number of follow-up requests. Directed allocation requests the least-confident vertical first blocks. Random allocation uses the exact expectation at the same quota. An incomplete follow-up retains the first prediction. Replacement and equal probability averaging use the same requests and completion policy.

The results include the entire grid from 0 to 100% in one-percentage-point steps, first-prediction corrections and losses at 30%, and timing estimates based on the portions of the recordings observed. Travel and settling delays of 5, 10 and 20 ms per requested change of recording are hypothetical. The [protocol](PROTOCOL.md) records the tests and timing rules fixed before producing the curves. The 30% outcomes were already known when these tests were specified.

## Results at 30%

| Square minus continuation in cohort accuracy (points) | R34-Hist | CNX-DiST | EventCLIP |
| --- | ---: | ---: | ---: |
| Replacement | −0.06 [−0.43, +0.35] | +0.19 [−0.16, +0.54] | −0.06 [−0.40, +0.27] |
| Averaging | +0.19 [−0.15, +0.55] | +0.34 [+0.02, +0.67] | +0.09 [−0.23, +0.39] |
| Reduction in directed-minus-random effect from replacement to averaging | +0.74 [+0.54, +0.94] | +0.50 [+0.32, +0.69] | +0.33 [+0.13, +0.52] |

Brackets give paired 95% whole-class intervals. The six square-versus-continuation two-one-sided tests meet the retrospective one-point practical equivalence criterion after Holm correction within that family (adjusted P = 0.0030 each). All six also pass at 0.7 points (largest adjusted P = 0.0130). The three interaction tests have adjusted two-sided P = 0.0015. [Equivalence](results/square_equivalence.csv) and [allocation](results/allocation_reduction.csv) tables include within-class intervals and unrounded results.

## Regenerate

From the repository root, install NumPy for the analysis and Matplotlib for the figures. The scripts read the per-photograph decisions, prior bootstrap arrays, and EventCLIP block timestamps from the sibling `extensions/reference_fusion` and `extensions/strong_reference` directories. These files are also contained in the [v1.9.0 results archive](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.9.0/capture-selection-results-v1.9.0.zip). The inputs require no new inference. Use fresh output directories to run:

```sh
python extensions/budget_inference/analyze.py --input-root . --output rebuilt-budget
python extensions/budget_inference/stop_check.py --input-root . --output rebuilt-budget
python extensions/budget_inference/plot.py --results rebuilt-budget --output rebuilt-budget-figures
```

The source of each model's first-block confidence determines the exact tie order. In either bootstrap scheme all quota curves rerank the sampled photographs before comparison. Every 30% point estimate and all matched 30% bootstrap draws are checked against the archived comparison (maximum absolute difference below 8 × 10⁻¹⁵ percentage points). With no requests, both policies return the first class. With every photograph requested, their results coincide. The independent grid check recomputes all 2,424 point estimates by explicit request membership.

[Budget estimates](results/budget_curves.csv) provide pointwise whole-class and within-class 95% intervals. [Event spans](results/timing.csv) are in milliseconds per photograph and [mechanism counts](results/mechanism.csv) count corrections and losses against stopping. [Minus-stopping estimates](results/minus_stopping.csv) give the paired return of each follow-up relative to the first prediction. The three `*_curves.npz` archives have one point-estimate tensor and two 2,000-draw tensors. The [verification file](results/verification.json) records their axis order and the input checksums.
