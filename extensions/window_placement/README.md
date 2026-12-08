# Window placement and first-scan request scores

The reference Event Histogram policies spend the same 10,800 requests on 36,000 photographs. Changing where the vertical observation begins changes both its confidence ordering and the blocks available for a second observation. To examine these changes separately, we crossed the two published lists of requests with the two sets of follow-up predictions. Each cell reports the change in cohort accuracy, in percentage points, from taking a 6-mm square recording in place of continued vertical observation. Parentheses give paired whole-class 95% bootstrap intervals. [Frozen analysis plan](PROTOCOL.md) · [Counts, contrasts and both interval designs](results/comparison.json)

| Photographs selected by | Initial-block follow-ups | Hash-window follow-ups |
| --- | ---: | ---: |
| Initial vertical confidence | −0.06 (−0.43 to +0.35) | −0.06 (−0.43 to +0.26) |
| Hash-placed vertical confidence | +0.43 (+0.07 to +0.82) | +0.84 (+0.50 to +1.16) |

The two request lists shared 6,145 photographs. When both lists were scored using the same initial-block predictions, substituting the hash-derived list increased the square-minus-continuation contrast by 0.49 points (0.24 to 0.75). At fixed hash-window predictions the increase was 0.91 points (0.64 to 1.17). Among 24,212 photographs with full square and continuation blocks under both conventions, the respective increases were 0.59 (0.28 to 0.92) and 0.51 points (0.20 to 0.81). Selecting before restriction retained 7,317 initial-block requests and 7,314 hash-derived requests. Both crossed cells are offline diagnostics. The hash convention requires information about recording length. [Original request lists and effective follow-up predictions](../reference_continuation/README.md)

The score analysis uses the established vertical and 6-mm square hash-placed crops. At the same 30% quota, selecting by a small difference between the top two class probabilities instead of low maximum softmax probability improved Histogram cohort accuracy by 0.200 points (within-class interval 0.019 to 0.369, whole-class interval 0.003 to 0.378). For ConvNeXt-Base the estimate was −0.042 points (within-class interval −0.169 to 0.097, whole-class interval −0.181 to 0.114). These are exploratory, pointwise intervals for score comparisons whose point estimates had already been examined. [Earlier score analysis](../square_budgets/README.md)

## Reproduce the numerical results

From the repository root, install its NumPy requirement and run the two commands. The first program replays the release’s 4,000 paired draws for the window comparison and its 4,000 score draws. It also checks both original window contrasts and both entropy controls draw by draw. The second reconstructs the source multiplicities, selects weighted quotas and checks every estimate and interval independently. To regenerate the outputs in a separate directory, add `--write-to runs/window-placement` to the first command.

```sh
python -m pip install -r requirements.txt
python extensions/window_placement/replay.py
python extensions/window_placement/verify.py
```

The four NumPy arrays contain one row per draw. Their column order is specified in `results/comparison.json`. Inputs, protocols and code refer to the same frozen source assignments across both window conventions and classifiers. [Input hashes and protocol timestamp](provenance.json) · [Verification record](results/verification.json)

## What the events say about motion direction

The acquisition description identifies two geared motors controlled by an Arduino. The three released reference archives each contained 50,000 recordings and no separate files with motor timestamps. In the inspected recordings, `event_data` contains pixel coordinates, timestamp and polarity. These files provide no synchronized measurement of instantaneous motor position. [N-ImageNet acquisition description](https://82magnolia.github.io/n_imagenet/) · [Release documentation](https://github.com/82magnolia/n_imagenet)

We evaluated an apparent motion-axis estimate on initial event blocks from one fixed calibration photograph per class. The calculation used event coordinates, times and polarities, without classifier outputs. It aligned eight time slices under candidate horizontal and vertical translations. Among 900 known vertical recordings, it classified 804 (89.3%) and identified the correct axis on 773 (96.1% of classified). Among 900 horizontal recordings, it classified 614 (68.2%) and identified the correct axis on 500 (81.4%). The frozen rule required at least 75% coverage and 80% agreement on each linear axis before applying the estimate to squares. Horizontal coverage fell short, so the square prefixes retain their recording-level trajectory label and their motor phase remains unknown. [Calibration records](results/calibration_axes.csv.gz) · [Gate results](results/axis_check.json)

To repeat the calibration check from raw events, place the unmodified `extracted_val_mode_6.zip`, `extracted_val_mode_7.zip` and `extracted_val_mode_3.zip` archives in one directory. The optional `--verify-archives` flag also recomputes the three whole-archive SHA-256 digests. The results directory contains only calibration estimates and counts, including ambiguous windows.

```sh
python extensions/window_placement/axis_check.py --archives inputs/events \
  --output runs/window-axis --verify-archives
```
