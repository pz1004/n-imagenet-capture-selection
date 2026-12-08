# Calibrated fusion on the reference trajectories

Three released classifiers each requested a follow-up for the 10,800 least-confident first vertical blocks among 36,000 test photographs. Continuation uses the next 30,000 vertical events. The horizontal and 6-mm square alternatives use the first 30,000 events of the corresponding recording. Every incomplete request retains the first prediction. For each classifier and action we fitted stacking and temperature-scaled product fusion on complete observations among its 1,350 least-confident first blocks from 4,500 labeled policy-calibration photographs.

| Model | Square minus continuation under stacking (accuracy points, whole-class 95% interval) |
| --- | --- |
| R34-Hist | +0.34 [−0.01, +0.72] |
| CNX-DiST | +0.46 [+0.16, +0.78] |
| EventCLIP | +0.25 [−0.08, +0.57] |

Only the ConvNeXt interval lay entirely above zero. The paired change from arithmetic probability averaging had an interval spanning zero for each model. All 1,000 class scores contributed to each calibration fit and each test decision. For uncertainty we independently resampled photographs within classes and jointly resampled whole classes, 2,000 draws per design, reranking the policy-calibration and test requests and refitting the two fusion rules in every draw. The analysis was specified before this computation on photographs examined previously.

## Results and score files

- `results/estimates.csv` gives cohort accuracy, the paired horizontal and square contrasts against continuation, and the paired change in each contrast from averaging.
- Each model directory contains the three per-photograph decision tables, effective classes if requested, completion and request flags, and counts of errors rescued and correct labels lost relative to the first block. Each `*_correct.npy` contains 4,001 rows (point, 2,000 within-class, 2,000 whole-class) and three columns (average, stacking, product). Each `*_parameters.npy` has the same row order and gives three stack weights, the first and follow-up inverse temperatures, the largest absolute gradient, and the number of final Newton iterations.
- The four first/continuation/horizontal/square EventCLIP policy tables have 4,500 rows each. The corresponding 1,000-way scores are supplied in the calibrated-reference EventCLIP policy-logit release asset. Existing test logits and the two CNN models' policy logits come from the [v1.8.0](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.8.0) and [v1.9.0](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.9.0) releases.

## Verify cohort accuracy from the released decisions

The [cohort accuracy table](results/cohort_accuracy.csv) gives all 27 classifier, follow-up and decision-rule combinations. Its denominator is all 36,000 test photographs. Each row includes the number of correct decisions, first-block errors corrected and correct first decisions overturned. The [stacking coefficients](results/stacking_coefficients.csv) give the three coefficients of the class score and the number of completed calibration requests for each fitted rule. The coefficients multiply the first and second class log probabilities and their minimum, in that order.

From this extension directory, the following check uses only Python's standard library and the committed decision and summary files. It reconstructs the three effective policy predictions for each photograph and follow-up, checks their correction and loss counts and extracts the coefficients of the nine fitted stacking rules.

~~~sh
python cohort_accuracy.py --output /tmp/fusion-cohort-check
cmp results/cohort_accuracy.csv /tmp/fusion-cohort-check/cohort_accuracy.csv
cmp results/stacking_coefficients.csv /tmp/fusion-cohort-check/stacking_coefficients.csv
~~~

## Refit the fusion rules from logits

Use Python 3.11 or later, NumPy, SciPy and a C++ compiler on Linux. From this extension directory, set `CNN_ASSETS` to the folder containing the four v1.8.0 reference logit ZIPs. Set `EVENTCLIP_REFERENCE` to the v1.9.0 reference-logit ZIP and `EVENTCLIP_POLICY` to the new calibrated-reference policy-logit ZIP. These files contain derived scores. No raw photographs or recordings are distributed here.

```sh
python prepare_inputs.py --cnn-assets "$CNN_ASSETS" --eventclip-reference "$EVENTCLIP_REFERENCE" --eventclip-policy "$EVENTCLIP_POLICY"
g++ -O3 -march=native -ffast-math -fopenmp-simd -shared -fPIC ../fusion/likelihood.cpp -o likelihood.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for model in R34-Hist CNX-DiST EventCLIP; do
  python fit_rules.py "$model" --workers 6
done
python report.py
python verify.py
```

By default these commands write fresh results to `recomputed/`. Set `FUSION_OUTPUT` to use another output directory. Each completed action can be resumed. The independent numerical check reconstructs all 972,000 effective classes from full score vectors, verifies five weighted fits/decisions per action and classifier, and checks the score-equation residuals. The summary also reproduces the previously archived reference averaging draws.

To regenerate the 4,500 EventCLIP policy logits per action from the original event archives, use `regenerate_policy.py` with the source checkouts, weights, class map and manifest specified in [the EventCLIP evaluation guide](../strong_reference/REGENERATION.md). Use `--stage first` or `--stage continue` with archive mode 6, `--stage horizontal` with mode 7 and `--stage square` with mode 3. Each run needs `--eventclip`, `--openai-clip`, `--nerv`, `--weights`, `--clip-weights`, `--class-map`, `--manifest`, `--archive`, `--stage` and `--output`. Batched mixed-precision scores can depend slightly on batch composition. Across 32 paired test anchors, all top classes matched and the largest absolute logit difference was 0.025.
