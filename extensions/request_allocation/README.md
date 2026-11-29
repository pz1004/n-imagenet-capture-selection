# Confidence-directed versus random follow-up requests

After a first vertical scan, how does directing requests to low-confidence photographs change the relative value of two follow-ups? In this retrospective N-ImageNet replay, continuation used the next block of up to 30,000 events from the same vertical stream. A switch used the first block from a separately recorded horizontal trajectory of the same photograph. An incomplete requested block retained the first vertical prediction and counted toward the workload.

| Histogram state | Horizontal minus continuation, directed | Horizontal minus continuation, uniform expectation | Directed minus uniform | Within-class 95% interval for the difference | Whole-class 95% interval for the difference |
|---|---:|---:|---:|---:|---:|
| Released | −1.222 | −0.809 | −0.414 | [−0.601, −0.223] | [−0.607, −0.215] |
| Adapted, five-run mean | +0.327 | +0.221 | +0.106 | [−0.062, +0.268] | [−0.073, +0.278] |

Values are percentage-point differences in final top-1 accuracy over all 36,000 test photographs. Positive values in the first two columns favor a horizontal follow-up. Confidence targeting increased the released classifier's preference for continuation. After adaptation, horizontal led under either allocation rule. Both intervals for the additional effect of targeting after adaptation include zero.

## Measurements and intervals

The [chronological score archive](../adapted_continuation/inputs/scores.npz) contains scores, predictions, source IDs, labels and completion flags for the released Histogram and five trajectory-specific adaptations. All six states share the same 4,500 labeled policy-calibration sources and 36,000 evaluation sources from 900 classes. Adaptation used another 4,500 sources without labels. The [per-source decisions](../adapted_continuation/results/decisions.csv.gz) identify each state's request indicator, its terminal predictions if requested, and the final predictions under the directed policy.

Within each state, let *gᵢ* indicate a confidence-directed request, *r* the actual fraction requested, and *dᵢ* the difference in terminal correctness between horizontal and continuation if photograph *i* is requested. Then horizontal minus continuation under directed requests is the mean of *gᵢdᵢ*. Its exact expectation under uniform random allocation of the same number of requests is *r* times the mean of *dᵢ*. The final contrast is the mean of (*gᵢ* − *r*)*dᵢ*. Both allocations use the same fitted terminal selectors.

The within-class bootstrap resamples photographs separately within each class in calibration and evaluation. The whole-class bootstrap resamples the 900 classes and uses the same class multiplicities in both splits. Each of the 2,000 draws per design refits the first-scan cutoff and both terminal selectors, computes the observed request fraction for each state, and preserves source pairing across actions and states. The five adapted contrasts are averaged within each draw. The reported 95% intervals use the 2.5th and 97.5th percentiles and condition on the trained models.

## Reproduce the results

From the repository root, install the NumPy and SciPy dependencies and run the replay into a fresh directory.

```sh
python -m pip install -r requirements.txt scipy
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python extensions/request_allocation/replay.py --output runs/request_allocation
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python extensions/request_allocation/verify.py --results runs/request_allocation
```

The replay reads the local [adapted-continuation inputs and policy code](../adapted_continuation/README.md) distributed since v1.3.0. It checks input hashes and compares the directed results in every draw with the archived chronological analysis. The verifier independently reconstructs the point contrasts from 216,000 source-by-state decisions, fits the policies with SciPy BFGS for ten draws per design, and checks all 84 interval endpoints. Omit `--results` to check the distributed results. To save a new verification record, supply `--receipt PATH`.

[Full-precision results](results/allocation.json) list the states and metrics in array order. The `release` field identifies the input release. The [within-class draws](results/bootstrap_within.npy) and [whole-class draws](results/bootstrap_class.npy) each have shape (2000, 7, 3), with axes for draw, classifier state and contrast. [Verification record](results/verification.json)
