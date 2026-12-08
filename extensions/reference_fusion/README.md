# Decisions from two event blocks on the reference trajectories

For each of 36,000 photographs, one classifier observed the beginning of the reference vertical scan. Its 10,800 lowest-confidence photographs received a follow-up. The alternatives were the next 30,000 vertical events, the first 30,000 horizontal events and the first 30,000 events from a separate 6-mm-diagonal square recording. Each alternative used the same requests within each model state. Incomplete attempts consumed a request and kept the first prediction.

We asked whether combining the two observations changes what switching to the square adds beyond continuing vertically. The primary terminal rule averages the two full softmax vectors with equal weights. The comparisons use the earlier replacement rule and a confidence-difference selector that can keep the first class. The selector was fitted independently for each path and model state on completed, exactly-one-correct pairs from 4,500 policy-calibration photographs. None of the 36,000 test photographs contributed to this fit. Previous studies examined other policy outcomes on these same test photographs. See [the dated analysis protocol](PROTOCOL.md).

## Results

Values are differences in top-1 cohort accuracy, in percentage points, with paired whole-class 95% intervals. The adapted row averages five frozen ResNet-34 fits.

| Classifier | Square minus continuation, replacement | Square minus continuation, averaging | Paired change with averaging | Square minus continuation, selector |
| --- | ---: | ---: | ---: | ---: |
| ResNet-34, event histogram | −0.06 [−0.43, +0.35] | +0.19 [−0.15, +0.55] | +0.25 [+0.08, +0.42] | +0.18 [−0.17, +0.51] |
| ConvNeXt-Base, DiST | +0.19 [−0.16, +0.54] | +0.34 [+0.02, +0.67] | +0.15 [−0.03, +0.32] | +0.35 [+0.04, +0.68] |
| Adapted ResNet-34, event histogram | −0.08 [−0.38, +0.24] | +0.19 [−0.09, +0.47] | +0.27 [+0.13, +0.41] | +0.06 [−0.21, +0.34] |

Using both observations reduced the number of correct first predictions overturned. For released ResNet-34, replacing the first block with the square rescued 1,391 errors and lost 854 correct predictions. Averaging rescued 1,308 and lost 572. Continuation also benefited from averaging. The square gained 0.55 points from averaging and continuation gained 0.30, producing the paired change of 0.25 points. Square minus continuation under averaging ranged from +0.08 to +0.30 across the five adapted fits (sample SD 0.08 points).

Keeping the first prediction available also changed how allocation affected the square relative to continuation. The table reports the square-minus-continuation contrast under confidence-directed allocation minus its expectation under uniform random allocation at the same quota. The final column is the paired change across terminal rules.

| Classifier | Replacement | Averaging | Averaging minus replacement |
| --- | ---: | ---: | ---: |
| ResNet-34, event histogram | +0.67 [+0.41, +0.94] | −0.07 [−0.29, +0.15] | −0.74 [−0.94, −0.54] |
| ConvNeXt-Base, DiST | +0.67 [+0.44, +0.91] | +0.17 [−0.03, +0.39] | −0.50 [−0.69, −0.32] |
| Adapted ResNet-34, event histogram | +0.43 [+0.23, +0.67] | +0.09 [−0.09, +0.28] | −0.34 [−0.50, −0.19] |

The estimates under averaging allow either sign for the effect of directing requests in each state. The directional allocation advantage observed under replacement therefore depended on how the terminal decision used the two observations. This comparison concerns the *relative* value of switching. An allocation policy can still improve accuracy over stopping.

Under uniform allocation, the expected excess of correct first predictions overturned by square rather than continuation is 0.30 times the difference in their loss counts over all 36,000 photographs. For the released ResNet-34 this excess declined from 483.6 under replacement to 97.2 under averaging. For ConvNeXt-Base it declined from 308.4 to 54.9. The per-photograph decision tables include the first class, true label and both candidate final classes for each rule.

The fixed-list, label-informed best of the three actions under averaging reached 44.38% for released ResNet-34, 52.97% for ConvNeXt-Base and a five-fit mean of 50.78% after adaptation. It chooses the action after observing the correctness of its output. The per-path either-input oracle in the counts files describes selection among the top predictions for that path. Averaging can classify a photograph correctly even if neither constituent top prediction is correct. For example, averaged square scores recovered 77 such photographs with released ResNet-34 and 54 with ConvNeXt-Base.

## Reproduction

Download `capture-selection-results-v1.8.0.zip`, all four `reference-*-logits-v1.8.0.zip` files, and `SHA256SUMS-v1.8.0.txt` into a directory named `assets`. The scripts read the ZIP members directly. They require Python 3.11 or later and NumPy. The analysis ran on CPU under Python 3.12.3 with double-precision softmax and percentile intervals. The output directory and worker count are configurable. [Input release](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.8.0)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python prepare.py --assets assets --output inputs
python analyze.py --assets assets --inputs inputs --output results --workers 7 --draws 2000
python verify.py --inputs inputs --output results
```

- `estimates.csv` identifies the model state, rule, allocation, metric and whether the estimate is absolute or a paired change from replacement. The within-class bootstrap resamples photographs within classes. The whole-class bootstrap resamples classes. Every draw refits the selectors and reranks the exact request quota.
- `decisions_STATE.csv.gz` gives one row per test photograph and model state. For each path, its replacement, average and selector columns give the effective final class *if requested*, including first-label fallback on incomplete attempts. Apply the request column to obtain the directed policy outcome.
- `counts_STATE.json` records counts and accuracies, calibrated selector parameters, complete requests, rescues, losses, correct third classes and label-informed ceilings.
- `axes.json` names the dimensions in `point.npy`, `within_class.npy` and `whole_class.npy`. The point array omits the leading draw axis. Percentile intervals for a change are computed after subtracting rules in each draw.
- The verification reports cover all 21 archived replacement comparisons and all seven request lists. Maximum softmax probabilities computed from the released logits matched the archived values exactly. All 192,000 replacement draw comparisons agreed within 1.4 × 10⁻¹⁴ points. An independent implementation rechecked 2,268,000 decision cells and reproduced selected draws via explicit row resampling and separate logistic fits.
