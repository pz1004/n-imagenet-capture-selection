# N-ImageNet capture selection

Does changing the camera's motion improve recognition once a scan is under way? This repository contains paired predictions for vertical, horizontal and square N-ImageNet recordings of the same photographs. In offline replay, the first vertical observation determines which photographs receive another block. For each requested photograph, we compare the next block of the same vertical recording with a block from a separate recording. Each motion setting was recorded in its own session, so the replay measures the recognition value of the available recordings. The time needed for a live camera to change motion was unmeasured.

Prediction archives, checkpoints and checksum files are available in the [companion data repository](https://github.com/pz1004/n-imagenet-capture-selection-data). The [data guide](DATA.md) identifies the downloads for each analysis.

## Continued acquisition as the baseline

Three classifiers each requested follow-ups on their 10,800 least-confident first observations among 36,000 test photographs from 900 classes. With 30,000 events per block from vertical onset, continued vertical acquisition recovered an estimated 82–104% of the 6-mm square recording's net gain over stopping, across the three classifiers and two decision rules. [Recovery estimates and paired error counts](extensions/continuation_benchmark/README.md)

At a common 30-ms acquisition deadline, the replay allowed 10 ms for the first vertical block, 10 ms for a hypothetical switch and 10 ms for a square observation. The continuing vertical scan could collect evidence throughout. Five of six point estimates favored continued vertical acquisition. Simultaneous intervals favored continuation for ConvNeXt-Base with probability averaging and for EventCLIP with either decision rule. [Deadline contrasts](extensions/switching_thresholds/deadline_contrasts.csv) · [Timing assumptions and reproduction instructions](extensions/switching_thresholds/README.md)

The switching analysis asks how much overhead a recording could justify relative to one continuation block if an additional correct classification were worth one second. At 30,000 events per block from vertical onset, a separate vertical setting allowed an estimated 43–60 ms for two convolutional classifiers and 8–17 ms for three supervised ResNet-34 fits. In the placement comparison on 35,616 photographs, the largest estimated allowance for the square was 8 ms at onset and 16 ms after skipping the first block. Every paired interval for the change with placement included zero. [Switching thresholds](extensions/switching_thresholds/decision_map.csv) · [Placement estimates and paired intervals](extensions/acquisition_deadline/README.md)

## Reproduce the manuscript figures and tables

Run the following from the repository root in a Unix shell with Python 3.12. The CPU replay was tested with Python 3.12.3, NumPy 2.4.6, SciPy 1.17.1, pandas 3.0.3 and Matplotlib 3.11.0. It starts from stored predictions and recorded acquisition times. The source photographs, raw event streams and a GPU are unnecessary for these checks.

```sh
mkdir -p runs/reviewer
cd runs/reviewer
python -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.4.6 scipy==1.17.1 pandas==3.0.3 matplotlib==3.11.0
assets=https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download
curl -fsSL -O "$assets/v1.17.0/balanced-timing-replay.zip"
curl -fsSL "$assets/v1.17.0/SHA256SUMS" -o timing.sha256
sha256sum -c timing.sha256
python -m zipfile -e balanced-timing-replay.zip timing
OPENBLAS_NUM_THREADS=1 python -B timing/replay.py
```

The replay reconstructs all 12 deadline contrasts and verifies 2,000 class resamples for each. For the standalone accuracies in Figure 3a, also download the two archives below into the same directory. Verify both before extraction.

```sh
curl -fsSL -O "$assets/v1.16.0/paired-budget-and-saccade-replay.zip"
curl -fsSL -O "$assets/v1.16.0/continued-acquisition-replay.zip"
curl -fsSL "$assets/v1.16.0/SHA256SUMS" -o controls.sha256
sha256sum --ignore-missing -c controls.sha256
python -m zipfile -e paired-budget-and-saccade-replay.zip blocks
python -m zipfile -e continued-acquisition-replay.zip controls
```

The commands below run from `runs/reviewer`. Paths beginning with `timing/`, `blocks/` or `controls/` refer to extracted archives.

| Manuscript result | Commands and numerical records |
| --- | --- |
| Figure 2, recognition at the deadline | `python -B timing/revision-equal-deadline-all/verify.py` recomputes the ordinary and extended continuation contrasts. The [12-row table](extensions/switching_thresholds/deadline_contrasts.csv) includes the cohort accuracies and simultaneous intervals. |
| Figure 3a, standalone accuracy and requested gain | `python blocks/revision-second-look-controls/prefixes/standalone_summary.py --output standalone.csv` gives correct counts on 36,000 photographs for each released classifier. `python controls/verify.py robustness` verifies the three supervised fits in `controls/robustness/nimg/*/standalone.npz`. The horizontal coordinate subtracts the first vertical accuracy. The vertical coordinate is `raw_per_100` for the replacement rule in the onset files used for Table 4. |
| Table 3, gains over stopping and recovery | `OPENBLAS_NUM_THREADS=1 python -B timing/revision-decision-map/analyze.py` writes `results/draws_*_30k.npz` below that script. In `gain`, action 0 is continuation and action 1 is the square. Row 0 holds the observed gains per request and rows 1–2,000 hold paired draws. Multiply the gains by 30 for cohort percentage points. Construct the joint intervals across six square-minus-continuation differences and six log recovery ratios with `simultaneous` in `sampling.py`. The [recovery CSV](extensions/continuation_benchmark/continuation-recovery.csv) shows the same point estimates with pointwise intervals. |
| Figure 3b and Table 4, switching-delay bounds | `python -B timing/replay.py` checks `timing/revision-decision-map/results/decision_map.csv` (square and alternate vertical) and `additional_horizontal.csv` in the same directory. Select `budget=30k`. Figure 3b uses replacement. Table 4 includes averaging. |
| Table 5 and Equation (5), corrections, losses and decision value | The count example below runs on the [per-photograph decisions](extensions/block_study/blocks/results). The matching onset rows in the [timing map](extensions/switching_thresholds/decision_map.csv) give the square-minus-continuation collection time in milliseconds per request. With equal error values, divide the differential collection time plus switching delay (both in seconds) by the net recognition advantage per request to obtain the required value of a correction. |

To print Table 3 with its simultaneous 95% intervals, first run the `analyze.py` command in the Table 3 row. The following calculation pairs the resamples across classifiers and rules before taking the joint critical value. Recovery is the gain from continuation over stopping divided by the gain from the square recording over stopping.

```sh
python - <<'PY'
from pathlib import Path
import sys
import numpy as np

folder = Path("timing/revision-decision-map")
sys.path.insert(0, str(folder))
from sampling import simultaneous

series, rows = [], []
for model in ("histogram", "convnext", "eventclip"):
    with np.load(folder / "results" / f"draws_{model}_30k.npz") as archive:
        gain = archive["gain"]
        scale = 100 * archive["k"] / archive["n"]
    for j, rule in enumerate(("replacement", "averaging")):
        cont, square = gain[:, 0, j], gain[:, 1, j]
        series.extend([scale * (square - cont), np.log(cont / square)])
        rows.append((model, rule, scale * square[0], scale * cont[0]))
estimates = np.column_stack(series)
low, high, _ = simultaneous(estimates)
limits = np.column_stack([estimates[0], low, high])
print("model rule square_gain_pp continue_gain_pp diff_pp low high recovery_pct low high")
for i, row in enumerate(rows):
    diff, log_ratio = limits[2*i : 2*i + 2]
    print(*row, *diff, *(100 * np.exp(log_ratio)))
PY
```

For Table 5, include all requested photographs, including incomplete follow-ups that retained the first prediction. This prints the counts of first errors corrected and first successes lost.

```sh
python - <<'PY'
from pathlib import Path
import pandas as pd

results = Path("../../extensions/block_study/blocks/results")
for path in sorted(results.glob("decisions_events30000_*.csv.gz")):
    requested = pd.read_csv(path).query("requested == 1")
    assert len(requested) == 10800
    first_correct = requested["first"] == requested["label"]
    for rule in ("replacement", "averaging"):
        for action in ("continue", "square"):
            final_correct = requested[f"{action}_{rule}"] == requested["label"]
            corrections = (~first_correct & final_correct).sum()
            losses = (first_correct & ~final_correct).sum()
            print(path.name, rule, action, corrections, losses)
PY
```

For unequal error values, Equation (5) weights the two counts separately. Against stopping, the unpriced break-even cost ratio is corrections divided by losses. Table 5 uses a simultaneous family of 18 estimates across classifiers, prediction rules, time charges and paired differences. The onset ledgers in `timing/revision-decision-map/ledgers/` and the class weights and reranking routines in `sampling.py` supply the paired inputs. To reconstruct the interval, rerank within each of the 2,000 class draws. For each rule, divide corrections by losses for the unpriced ratio. For the priced ratio, subtract the mean collection time plus 10 ms (in seconds) from corrections per request before dividing by losses per request, at one second per correction. Within each classifier and pricing scenario include the two rule ratios and their paired difference. Pass all 18 columns to the same `simultaneous` function. The archives provide the numerical inputs for this calculation and Figure 3. The final cost-table and figure-formatting scripts are outside these archives.

## Results reported in the text

Repository links below open individual numerical tables. Paths beginning with `controls/`, `blocks/` and `timing/` use the extraction directories in the commands above for the [continued-acquisition archive](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.16.0/continued-acquisition-replay.zip), [paired-budget archive](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.16.0/paired-budget-and-saccade-replay.zip) and [balanced-timing archive](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.17.0/balanced-timing-replay.zip), respectively. Cohort accuracy differences below are in percentage points across 36,000 photographs unless a row specifies another denominator.

| Manuscript location and result | Source and calculation |
| --- | --- |
| Section 3.1 and Figure 1. Event alignment did not reliably recover the sweep axis. | `controls/device-and-orientation/recipes/calibration_angles.csv.gz` and `measure.py` in the same directory. Of 900 prefixes per known axis, 459 vertical and 265 horizontal prefixes passed the alignment filter (`assigned=1`). Of those, 445 and 172, respectively, were within 22.5° of the nominal axis. |
| Section 3.4. The pan–tilt event rate reached 50% and 90% of its later level 31–46 ms after a command. | `controls/timing/study/response-time/reference_windows.json`, using `reference_ms=[40,60]`. The 50% and 90% crossings were 31 and 41 ms after the second command, and 33 and 46 ms after the third. |
| Section 4.2. Directing requests improved the square-minus-continuation contrast by 0.67 points for R34-Hist replacement. | In the [block comparisons](extensions/block_study/blocks/results/robustness.csv), subtract the random `point_pp` from the directed `point_pp` for `events,30000,histogram,replacement`. Both use a 30% request budget. |
| Section 4.2. With a vertical start, horizontal lost 3.25–6.97 net correct decisions per 100 requests in the third richest in vertical edges. | `controls/device-and-orientation/diagnostics/rgb_results.csv`. Read `per100` for `action=H, group=high`. Each model's group contains 3,600 requested photographs. |
| Section 4.2. With a horizontal start, vertical gained 2.95–5.61 cohort points over continued horizontal acquisition. | In the [alternate-start estimates](extensions/budget_starts/results/estimates.csv), select `population=all, start=horizontal, follow=vertical, metric=minus_continuation` for the three released classifiers and both rules. |
| Section 4.2. Horizontal starting accuracy rose from 24.1% to 48.0–48.4% with supervised fitting. With a vertical start, continuation recovered 88–98% of the square gain over stopping. | For released R34-Hist, `blocks/revision-second-look-controls/prefixes/standalone_summary.csv` gives 8,692 correct out of 36,000 on H. For the three supervised fits, use `horizontal_first_pct` in `controls/robustness/nimg_vertical_control.csv` and `recovery_pct_point` in `controls/robustness/nimg_results.csv`. Each fit's held-out predictions and fold assignments are in `controls/robustness/nimg/<seed>/standalone.npz` and `ledger.npz`. |
| Section 4.2. At 20 ms, the square gained 0.44–1.14 points over continuation. The median first vertical window contained 52,958 events. | Read the directed `point_pp` entries for `window=time, budget=20000` in the [block comparisons](extensions/block_study/blocks/results/robustness.csv). The [coverage table](extensions/block_study/blocks/results/coverage.csv) gives `median_events` for `vertical,time20000_prefix`. |
| Section 4.2. At 60,000 events, the square gained 0.28–1.53 points. Continued vertical acquisition completed about 70–74% of requests and the separate vertical setting about 97%. | Use the directed `point_pp` entries for `window=events, budget=60000` in the [block comparisons](extensions/block_study/blocks/results/robustness.csv). In `timing/revision-decision-map/results/60k_completion_check.csv`, select `action=Vp` for the three released classifiers and divide `continuation_complete` or `candidate_complete` by `requests`. |
| Section 4.2. On the 35,616 photographs eligible at both placements, the largest square delay estimate was 8 ms at onset and 16 ms after the offset. The full-cohort onset estimate was 9 ms. | The [placement table](extensions/acquisition_deadline/fixed-offset.csv) gives `continue_ms` for `onset_common`, `offset_common` and `onset_all`. The maxima occur for CNX-DiST averaging at one second per extra correct decision. All [paired intervals for the change in placement](extensions/acquisition_deadline/fixed-offset-changes.csv) include zero. |
| Section 4.2. The fitted chooser gained 0.55 cost-adjusted points for R34-Hist over the better constant action. | `timing/subgroups/chooser.csv` gives `estimate=0.54621` for R34-Hist with probability averaging, a 10-ms switching charge and one second per correction. The simultaneous interval spans 0.13–0.96 points. |
| Section 5.3. Both the first and follow-up predictions were wrong on about 67–78% of completed requests. | In the [recording error counts](extensions/continuation_benchmark/recording-error-overlap.csv), divide `both_wrong_completed` by `completed` for each classifier and recording. The 12 percentages range from 67.12% to 78.21%. |

## Analyses and downloads

Each guide identifies the inputs and gives the CPU replay commands. For the switching thresholds and deadline contrasts, download `balanced-timing-replay.zip` and its `SHA256SUMS` file from the timing guide. The archive contains the source identifiers, predictions, timings, class resamples and verification script. The data guide describes the join keys and inputs for the other comparisons. [Timing archive and checksum](extensions/switching_thresholds/README.md#reproduce-the-analyses) · [Data guide](DATA.md) · [Repository file checksums](data_manifest.csv) · [Technical companion on continued acquisition and saccade timing][companion]

| Comparison | Analysis guides |
| --- | --- |
| Continuous collection, motion setting and block duration | [Block study](extensions/block_study/README.md), [same-axis and event-count controls](extensions/recording_controls/README.md), [paired second observations](extensions/paired_replay/README.md), [N-Caltech101 timing and N-ImageNet image-gradient controls](extensions/observation_controls/README.md) |
| Order, placement and follow-up trajectory | [Scan order](extensions/scan_order/README.md), [chronological continuation](extensions/continuation/README.md), [follow-up trajectory](extensions/path/README.md), [3-mm and 6-mm square recordings](extensions/variant5/README.md), [window placement](extensions/window_placement/README.md), [alternate starts](extensions/budget_starts/README.md) |
| Which photographs receive another capture? | [Directed and random requests](extensions/request_allocation/README.md), [first-block event rate](extensions/prefix/README.md), [square-scan request scores](extensions/square_budgets/README.md), [request-budget curves](extensions/budget_inference/README.md) |
| Classifiers and adaptation | [ResNet-34 Event Histogram](extensions/reference_continuation/README.md), [DiST](extensions/dist/README.md), [ConvNeXt-Base](extensions/convnext/README.md), [ConvNeXt-Base continuation](extensions/convnext_continuation/README.md), [EventCLIP](extensions/strong_reference/README.md), [calibration-only adaptation](extensions/adaptation/README.md), [five adaptation runs](extensions/multiseed/README.md), [adapted continuation](extensions/adapted_continuation/README.md), [adaptation on the reference recordings](extensions/reference_adaptation/README.md) |
| How to combine first and follow-up predictions | [Probability averaging and capture selection](extensions/reference_fusion/README.md), [averaging corrections and losses](extensions/averaging_counts/README.md), [product fusion and stacking](extensions/fusion/README.md), [calibration-fitted fusion](extensions/calibrated_reference/README.md) |

Aggregate tables can also be downloaded for [adaptation and follow-up trajectories][adaptation-tables], [scan order and continuation][scan-order-tables], [DiST and fusion][fusion-tables], [request allocation][allocation-tables] and [ConvNeXt-Base][convnext-tables]. Full score arrays are available for the [fusion comparison][fusion-logits] and the [ConvNeXt-Base replication][convnext-logits].

## Confidence ranking and capture selection

The Mini N-ImageNet pilot used 100 classes. The confirmation used the remaining 900 classes, with 9,000 photographs for calibration and 36,000 for evaluation. With the Event Histogram classifier and up to 30,000 events per capture, confidence ranked the correct scan first on 75.61% of vertical-only successes and 68.33% of horizontal-only successes. The equal-weight mean was 71.97%. Across all 36,000 photographs, using the more confident scan corrected 2,015 errors and introduced 1,875 relative to using vertical alone. Cohort accuracy rose from 37.08% to 37.47%.

### Reproduce the ranking and selection results

From the repository root, use Python 3.11 or later in a virtual environment. The analysis of the included tables requires NumPy and runs on a CPU.

```sh
python -m pip install -r requirements.txt
python analysis/verify.py --bootstrap
```

The verification command checks the file hashes, recomputes counts and rates from saved predictions, and checks the primary bootstrap intervals. To recompute individual analyses, run the following from the same directory.

```sh
python analysis/ranking.py events30k histogram msp
python analysis/paired_intervals.py --output intervals.json
python analysis/capture_policies.py --output policies.json
python analysis/orientation.py events30k histogram --output orientation.json
```

The ranking analysis reports each directional win rate, their equal-weight mean, and how a cutoff calibrated to 70% coverage transfers between directions. The paired intervals compare outcomes on the same images and also resample whole classes. The capture-policy analysis compares the raw confidence rule with an exploratory fitted threshold and a single square scan. The orientation analysis tests whether whole-photograph gradient energy improves prediction after accounting for confidence, event count and crop duration.

The scan-order, continuation and adaptation comparisons reuse evaluated photographs. For the comparison between square recordings, the request rules were fixed before inference on variant 5. The replay preserves the class-balanced source assignments. To refit the policies and recompute their 2,000-draw intervals, run the following in a Unix shell. On Windows, run each Python command with the comparison name in place of the shell variable.

```sh
python analysis/verify_acquisition.py
for comparison in scan_order variant5 continuation multiseed; do
  OPENBLAS_NUM_THREADS=1 python "extensions/$comparison/replay.py" --output "runs/$comparison"
done
python analysis/verify_acquisition.py --replayed runs
```

## Transfer to two further trajectories

The transfer test uses paper variants 1 and 2, with variant 1 as the first capture. Both settings cover the same 9,000 calibration and 36,000 test photographs as the original linear pair. The following commands recompute the two calibration forecasts, compare the held-out policies, reconstruct the accuracy-versus-acquisition curves, and check temperature-scaled choices and probability averaging.

```sh
python analysis/verify_chronology.py
python analysis/trajectory_transfer.py --bootstrap --output runs/trajectory_gain.json
python analysis/trajectory_sequential.py --pair old --output runs/sequential_old.csv
python analysis/trajectory_sequential.py --pair new --output runs/sequential_new.csv
python analysis/trajectory_baselines.py
```

On the transfer pair, the frozen Histogram selector gained 1.07 percentage points over the first scan. The forecast carried over from the original pair was +2.06 points, while the direct calibration forecast was +1.18. With a second scan requested for 30.77% of images, first-scan confidence gave 43.85% accuracy compared with 43.46% for random requests at the same rate (paired difference +0.39 points, within-class 95% interval +0.27 to +0.51).

The directed requests yielded 2.32 net additional correct classifications per 100 extra scans, compared with 1.07 for random requests at the same rate. A single training-matched square scan reached 46.84%. These comparisons count acquisitions during offline replay.

## Gain transfer and the number of target labels

The transfer breakdown measures how much the change in accuracy on discordant pairs comes from the mix of directional successes and from the fraction of each subgroup the rule selects correctly. The labeling analysis estimates how accurately the gain can be measured using fewer labeled source photographs. Its second comparison restricts labeling to photographs where the frozen selector changes the predicted class. Both approaches use recordings from both trajectories on the calibration pool.

The following commands recompute the retrospective tables and compare them with the archived estimates. The scripts create the output directories. The files match byte for byte in the study’s NumPy environment. On other platforms, compare floating-point outputs using numerical tolerance.

```sh
python analysis/trajectory_attribution.py --output runs/trajectory_attribution.json
python analysis/label_budget.py --output runs/label_budget.csv
cmp runs/trajectory_attribution.json tables/trajectory_attribution.json
cmp runs/label_budget.csv tables/label_budget.csv
```

The label-budget estimates use NumPy. To reproduce the plot, install Matplotlib and add `--figure runs/label_budget.pdf` to the label-budget command.

The [frozen trajectory-transfer protocol](provenance/FROZEN_PROTOCOL.md) and the [test-inference record](provenance/test_release.json) document when calibration forecasts were fixed and when test inference began. The chronology check verifies their order and the hashes of the eight prediction CSVs reconstructed from the combined data.

## Data and inputs

The `data/` directory holds the source assignments, paired scores and predictions, crop measurements, image-orientation features and derived comparison labels. The `tables/` directory contains the estimates and uncertainty intervals. File names, join keys, class labels, units and integrity checks are documented in the [data guide](DATA.md).

Kim et al. distribute the event recordings and original ResNet-34 checkpoints. The input inventory identifies the archives and initial classifiers. Yasuki et al. distribute the ConvNeXt-Base event teacher, whose configuration and checkpoint hashes accompany the replication. ImageNet manages access to the original photographs. [N-ImageNet project](https://82magnolia.github.io/n_imagenet/) · [Input inventory](data/input_releases.csv) · [ConvNeXt-Base classifier](https://github.com/snskysk/event2rgb-distillation/tree/4e18791efe2a547d9b1c2fab8e272df0777f491e) · [Replication provenance](extensions/convnext/provenance.json) · [ImageNet downloads](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php)

## Regenerate measurements from the original inputs

The optional scripts in `regeneration/` work with locally obtained inputs. Install their dependencies with `python -m pip install -r regeneration/requirements.txt`. For example, to recreate the full vertical Histogram and Timestamp Image predictions, give the script the vertical validation archive, the two full-model checkpoints and a new output directory.

```sh
python regeneration/infer.py full vertical events30k \
  --archive /path/to/extracted_val_mode_6.zip \
  --histogram "/path/to/Event Histogram/best.tar" \
  --timestamp "/path/to/Timestamp Image/best.tar" \
  --output runs/vertical
```

For the matching horizontal run, select `horizontal` and supply the mode 7 archive. Each run writes a per-image row index and both logit arrays. The original inference used batches of 32. A different batch size can slightly change floating-point confidence scores. With both runs complete, use `python regeneration/fusion.py runs/vertical runs/horizontal runs/fusion` to recompute the probability-averaging comparison.

To regenerate the trajectory-transfer logits, use `full variant1` (mode 1) or `full variant2` (mode 5) with the corresponding archive and specify `--split calibration` or `--split test`. For example, give the four result folders for one window to the temperature and fusion script.

```sh
python regeneration/trajectory_baselines.py --model histogram \
  --first-cal runs/variant1-cal --first-test runs/variant1-test \
  --second-cal runs/variant2-cal --second-test runs/variant2-test \
  --output runs/new_events30k_histogram_baselines.csv
```

To regenerate the whole-photograph orientation measurements, run `python regeneration/rgb_features.py --images /path/to/validation-jpegs --output runs/orientation-features.csv`. Both the inference and RGB commands accept `--source-id` to process one photograph. The supplied tables support the analyses above without downloading any raw inputs.

To repeat the display-registration check, run `python regeneration/registration.py --images /path/to/validation-jpegs --vertical /path/to/extracted_val_mode_6.zip --horizontal /path/to/extracted_val_mode_7.zip --output runs/registration`. The script fits the display geometry on 60 calibration photographs and evaluates it on another 60. The study used the whole-photograph measure because the fitted geometry missed the prespecified accuracy criterion.

## License

The [MIT License](LICENSE) applies only to original source code written by the project contributors, including analysis, replay and regeneration code. Third-party code and dependencies retain their own licenses, including upstream portions of files that also contain original contributions.

The code license excludes datasets, photographs, event recordings, model weights and checkpoints, predictions, tables, figures, and standalone documentation such as the technical companion. These exclusions also apply to release assets. [Data and model sources](DATA.md)

[adaptation-tables]: https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.1.0/capture-selection-results-v1.1.0.zip
[scan-order-tables]: https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.2.0/capture-selection-results-v1.2.0.zip
[fusion-tables]: https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.3.0/capture-selection-results-v1.3.0.zip
[allocation-tables]: https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.4.0/capture-selection-results-v1.4.0.zip
[convnext-tables]: https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.5.0/capture-selection-results-v1.5.0.zip
[fusion-logits]: https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.3.0/fusion-transfer-logits.zip
[convnext-logits]: https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.5.0/convnext-base-logits.zip
[companion]: https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.15.0/replay-companion.pdf
