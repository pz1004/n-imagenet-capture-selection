# N-ImageNet capture selection

When does a second physical scan improve recognition, and can the first scan identify the photographs worth scanning again? This repository contains paired predictions and analysis code for vertical, horizontal and square N-ImageNet recordings of the same photographs.

The Mini N-ImageNet pilot used 100 classes. The confirmation used the remaining 900 classes, with 9,000 images for cutoff calibration and selector fitting and 36,000 for evaluation. With Event Histogram and up to 30,000 events per capture, confidence ranked the correct scan higher in 75.61% of vertical-only successes and 68.33% of horizontal-only successes. The equally weighted mean was 71.97%. Across all 36,000 images, selecting the more confident scan corrected 2,015 errors and lost 1,875 correct predictions relative to always using the vertical scan. Accuracy rose from 37.08% to 37.47%.

## Continued acquisition in v1.15.0

At 30,000 events per block, continuing the current N-ImageNet scan recovered at least 82% of the gain from a square prefix over stopping, across three fixed classifiers and two decision rules. The release compares how the follow-ups correct and overturn first decisions. Three five-fold runs test the timing of later observations on N-Caltech101. [Results and replay instructions](extensions/continuation_benchmark/README.md) · [v1.15.0 release](https://github.com/pz1004/n-imagenet-capture-selection/releases/tag/v1.15.0)

## Observation controls in v1.14.0

The five-fold N-Caltech101 replay distinguishes the start of a later commanded movement from its matching phase and includes all 8,709 recordings. The N-ImageNet controls relate source-image gradients to event rates and recognition on the same photographs. The label-budget analysis separates fixed classes from changes in the class mix. [Reproduction instructions](extensions/observation_controls/README.md) · [v1.14.0 release](https://github.com/pz1004/n-imagenet-capture-selection/releases/tag/v1.14.0)

## Paired second observations in v1.13.0

At a 30% request rate, the primary N-ImageNet comparison evaluated a square prefix and uninterrupted vertical collection on the same photographs. This release includes follow-up accuracies and probability averaging, gradient subgroups, request-score comparisons, and a check of projected annotation precision. On a second dataset, N-Caltech101, replacing continuation with a 25-ms block from the third commanded saccade cost 2.24 accuracy points across 1,742 test photographs. [Reproduction instructions](extensions/paired_replay/README.md) · [v1.13.0 release](https://github.com/pz1004/n-imagenet-capture-selection/releases/tag/v1.13.0)

## Same-axis and event-count controls in v1.12.0

In the 20-ms vertical-start replay, a separate vertical recording with a different nominal frequency and amplitude outperformed the square by 0.75–2.90 cohort accuracy points under directed requests. The square itself improved on uninterrupted continuation. The release adds paired same-axis comparisons, event-count and normalization controls, per-item cutoffs, label-budget projections and the standalone technical appendix. [Code and results](extensions/recording_controls/README.md) · [v1.12.0 release](https://github.com/pz1004/n-imagenet-capture-selection/releases/tag/v1.12.0)

## Event count and elapsed time in v1.11.0

When the first vertical scan triggered a follow-up on 30% of photographs, a second 30,000-event block gave similar cohort accuracy whether it came from the same vertical recording or a separate 6-mm square scan. At a fixed duration of 20 ms, the square improved accuracy by 0.44–1.14 percentage points across three classifiers and two decision rules. All six paired whole-class intervals excluded zero. The release includes the recording-length audit, per-photograph decisions, logits, bootstrap draws, error and orientation analyses, and calibration-fitted action selectors. [Block-study results and replay](extensions/block_study/README.md) · [v1.11.0 release](https://github.com/pz1004/n-imagenet-capture-selection/releases/tag/v1.11.0)

## Starting trajectory, request budget and fusion in v1.10.0

At a 30% request quota, replacing a horizontal first prediction with a vertical follow-up gained 2.95–5.61 percentage points over continuing horizontally across the three classifiers. From a 6-mm-diagonal square start, the gain over square continuation was 0.62–1.64 points. From vertical, the square and continuation met the retrospective one-point equivalence criterion under replacement and arithmetic averaging. [Starting-trajectory replay](extensions/budget_starts/README.md) · [Budget sweep and paired tests](extensions/budget_inference/README.md)

The fitted-fusion analysis reports full-cohort accuracies for averaging, stacking and temperature-scaled product, along with corrections, losses and fitted coefficients. The averaging counts show what changed on individual photographs. Under random requests from horizontal, averaging helped continuation more than a vertical follow-up for both convolutional models. The vertical follow-up's gain over continuation fell from 4.43 to 3.75 points for R34-Hist and from 4.67 to 3.64 for CNX-DiST. [Fitted fusion](extensions/calibrated_reference/README.md) · [Averaging counts and verification](extensions/averaging_counts/README.md)

The [v1.10.0 release](https://github.com/pz1004/n-imagenet-capture-selection/releases/tag/v1.10.0) contains an aggregate results archive and two archives of classifier logits. To reproduce counts and uncertainty estimates, use the tagged repository and extract the aggregate at its root. Reconstructing predictions from logits also uses score files from v1.8.0 and v1.9.0 as described in the individual analyses.

## Reference follow-up decisions in v1.9.0

For each model, 10,800 of 36,000 test photographs received a follow-up chosen by confidence in the first vertical block. Averaging the first and follow-up class probabilities changed the 6-mm square’s return relative to continuing vertically. With the released ResNet-34 histogram model, averaging raised the square-minus-continuation difference by 0.25 percentage points (whole-class 95% interval +0.08 to +0.42). For ConvNeXt-Base with DiST input the paired change was +0.15 points (−0.03 to +0.32). After adaptation the mean change across five ResNet-34 fits was +0.27 points (+0.13 to +0.41). The protocols, source-level decisions, fitted selectors and bootstrap draws are available in the [reference fusion comparison](extensions/reference_fusion/README.md).

The [transformer replication](extensions/strong_reference/README.md) tests the fine-tuned EventCLIP ViT-B/16 on the same 30,000-event observation budget, using its own initial ranking. The authors report 53.20% top-1 accuracy on their native original-condition input. The verified reconstruction scored 26,590/50,000 (53.18%) by averaging probabilities across valid views. Restricting each original recording to its initial 30,000 events gave 22,373/50,000 (44.746%). On 36,000 paired reference recordings, its directed square-minus-continuation contrast was −0.06 points with replacement and +0.09 points with averaging (whole-class 95% interval −0.23 to +0.39). [v1.9.0 release](https://github.com/pz1004/n-imagenet-capture-selection/releases/tag/v1.9.0)

## Adaptation on the reference recordings in v1.8.0

The next vertical block supplies a same-pass control for switching to a separately recorded 6-mm square or matched horizontal prefix. Across five adapted Event Histogram classifiers the square-minus-continuation contrast was -0.08 points (whole-class 95% interval -0.38 to +0.24), with a paired change of -0.02 points (whole-class 95% interval -0.46 to +0.37) from the released model. Each state allocated 10,800 requests on its own first-scan confidences and evaluated every alternative on that same list. Source-level calibration forecasts, joint correctness counts, fixed-list sensitivity and all paired draws are available in the [replay and results](extensions/reference_adaptation/README.md). [v1.8.0 release](https://github.com/pz1004/n-imagenet-capture-selection/releases/tag/v1.8.0)

## ConvNeXt continuation and window placement in v1.7.0

Starting from 47.06% correct on the initial vertical block, ConvNeXt-Base reached 48.28% with vertical continuation, 46.30% with horizontal, and 48.47% with the square. The 6-mm square minus continuation gave +0.19 percentage points across all 36,000 photographs (whole-class 95% interval −0.16 to +0.54). The square alone was correct on 1,187 requests and continuation alone on 1,119. Horizontal trailed continuation by 1.99 points on ConvNeXt. Directing requests shifted its square-minus-continuation contrast toward the square by 0.67 points versus uniform allocation (whole-class interval +0.44 to +0.91). The corresponding Event Histogram difference was −0.06 points. Subtracting the Histogram contrast from the ConvNeXt contrast on paired photographs gave +0.25 points (−0.13 to +0.62). Each classifier used its own 10,800 least-confident initial vertical observations. Their request lists shared 5,408 photographs. [Chronological comparison](extensions/convnext_continuation/README.md)

For Histogram, the square-minus-continuation contrast was −0.06 points on the prefix request list with either set of follow-up observations. On the hash-derived request list it was +0.43 with prefix follow-ups and +0.84 with the original hash windows. Both lists contain 10,800 photographs. The estimates describe offline policies at a fixed number of requests. [Window and score analyses](extensions/window_placement/README.md)

## Reference continuation and square-scan budgets in v1.6.0

What does a change of trajectory add once a vertical scan is in hand? The released Event Histogram classifier requested follow-ups on the 10,800 lowest-confidence vertical prefixes among 36,000 photographs. Continuing vertically gave 39.79% cohort accuracy, taking a separately recorded 6-mm square prefix gave 39.73%, and the first block alone gave 38.24%. Only the square was correct on 1,133 requests and only continuation on 1,155. Correctness differed on 2,288 requests, with 22 additional correct decisions for continuation overall. The square-minus-continuation difference was −0.06 percentage points (whole-class 95% interval −0.43 to +0.35). Directing the same number of requests narrowed the square’s deficit under uniform allocation by 0.67 points (0.41 to 0.94). The original, hash-placed first windows gave a different result, with a 0.84-point square advantage across the cohort and 0.42 points on sources with both full follow-ups. [Paired results, per-source decisions and CPU replay](extensions/reference_continuation/README.md)

A separate experiment uses hash-placed windows and varies the fraction of photographs receiving the 6-mm square from 0 to 100%. The curves compare first-scan maximum softmax probability (MSP), predictive entropy, the top-two probability margin, expected uniform allocation and a label-informed ceiling. Event Histogram also has a calibration-fitted gain predictor. At 30%, low MSP outperformed high entropy by 0.50 points for Histogram and 0.23 points for ConvNeXt-Base. The fitted Histogram rule gained 0.14 points over MSP (whole-class interval −0.09 to +0.36). [Budget curves and CPU replay](extensions/square_budgets/README.md) · [v1.6.0 release](https://github.com/pz1004/n-imagenet-capture-selection/releases/tag/v1.6.0)

## Independent-backbone replication in v1.5.0

For a DiST ConvNeXt-Base event classifier, the 6-mm square recognized fewer photographs on its own than the reference vertical scan (44.31% versus 45.57%). Assigning 10,800 square scans to the least-confident vertical predictions gave 47.24% cohort accuracy. Uniformly allocating the same requests would give 45.19% in expectation. The paired advantage was 2.05 percentage points (95% interval 1.83–2.26 within classes and 1.80–2.30 across whole classes). These results use the same 36,000 photographs as the ResNet-34 comparisons. [Protocol, results and replay](extensions/convnext/README.md) · [Full logits and predictions](https://github.com/pz1004/n-imagenet-capture-selection/releases/download/v1.5.0/convnext-base-logits.zip) · [Numerical summaries](https://github.com/pz1004/n-imagenet-capture-selection/releases/download/v1.5.0/capture-selection-results-v1.5.0.zip)

## Directed versus random requests in v1.4.0

Would the choice between continuing a vertical scan and switching to horizontal change if the same number of extra scans were allocated at random? On the 36,000 evaluation photographs, confidence targeting widened the released Event Histogram classifier's advantage for continuation by 0.41 percentage points. After trajectory-specific adaptation, horizontal led under either allocation. Targeting shifted horizontal minus continuation by a further +0.11 points, with a whole-class 95% interval of −0.07 to +0.28. The comparison uses the exact random expectation at each state's observed workload. [Methods, results and replay commands](extensions/request_allocation/README.md) · [v1.4.0 numerical summary](https://github.com/pz1004/n-imagenet-capture-selection/releases/download/v1.4.0/capture-selection-results-v1.4.0.zip)

## Adapted continuation, DiST and fusion in v1.3.0

These three retrospective analyses use the same 36,000 evaluation photographs. The [release](https://github.com/pz1004/n-imagenet-capture-selection/releases/tag/v1.3.0) includes a [numerical summary](https://github.com/pz1004/n-imagenet-capture-selection/releases/download/v1.3.0/capture-selection-results-v1.3.0.zip) and a separate [fusion logits download](https://github.com/pz1004/n-imagenet-capture-selection/releases/download/v1.3.0/fusion-transfer-logits.zip). Each analysis directory gives the replay commands and identifies its calibration data.

| Analysis | Held-out result |
|---|---|
| [Adapted continuation](extensions/adapted_continuation/README.md) | At a cutoff calibrated for 30% requests, switching from vertical to horizontal cost the released Histogram 1.22 percentage points relative to continuing vertically. Across five adapted states, switching gained 0.33 points (paired 95% within-class interval 0.10 to 0.54). The square follow-up had the highest mean accuracy in both classifier conditions. |
| [DiST](extensions/dist/README.md) | The original-condition check gave 24,217 correct out of 50,000 (48.434%). On matched vertical and horizontal trajectories, the equally weighted confidence-ranking rate was 71.79%, while switching by confidence reduced accuracy by 0.51 points over vertical alone. In chronological replay, vertical continuation beat a horizontal follow-up by 1.09 points. |
| [Product fusion and stacking](extensions/fusion/README.md) | With both scans on every source, stacking gained 368 correct predictions over the local selector, or 1.02 points (paired 95% within-class interval 0.78 to 1.30). It recovered 435 photographs both single scans had missed. At 30% requests, stacking reached 44.47% and the temperature-scaled product reached 44.43%. |

## Scan order, motion setting and continuation in v1.2.0

The [v1.2.0 results download](https://github.com/pz1004/n-imagenet-capture-selection/releases/download/v1.2.0/capture-selection-results-v1.2.0.zip) collects the numerical summaries for these four comparisons. The repository also contains the source-level inputs, decisions and replay code.

| Analysis | Result on the 36,000 evaluation photographs |
|---|---|
| [Scan order](extensions/scan_order/README.md) | With 10,800 extra scans, square first and optional vertical reached 48.49%. Reversing the order reached 46.63%, even though adding square yielded the larger gain over vertical alone. |
| [Variant 5](extensions/variant5/README.md) | On identical requests after reference vertical, accepting the 6 mm square instead of horizontal improved Event Histogram accuracy by 1.83 points. The original 3 mm square gained a further 3.40 points. Timestamp Image gave the same ordering. |
| [Chronological continuation](extensions/continuation/README.md) | With 10,683 requests, selecting between consecutive vertical blocks reached 43.99%, switching to horizontal reached 42.77%, and switching to the original square reached 45.36%. Mean observed event spans per photograph were 18.83, 19.06 and 19.13 ms, respectively. |
| [Five adaptation runs](extensions/multiseed/README.md) | At a 30% quota, adaptation increased the gain from horizontal rescans over each model's own vertical first scan by 1.21 points on average. With locally fitted selectors, the square follow-up's advantage over horizontal fell from 2.76 points to 0.85. |

The scan-order, continuation and adaptation analyses reuse previously examined recordings. For variant 5, the photographs and published benchmark accuracies were known; the [protocol and request rules](extensions/variant5/README.md) were fixed before inference on the new test recordings. All four analyses use the original class-balanced source assignments. Capture counts and observed event spans come from offline replay. Hardware switching time and energy were unmeasured.

Install the CPU dependencies with `python -m pip install -r requirements.txt`. The following commands run from the repository root on Python 3.11 or later. The first command checks the released requests and accuracy counts directly. The loop refits all policies and computes both sets of 2,000-draw intervals. The final check compares those outputs against the published results. Unix shells are shown below. Windows users can run each Python command separately with the same arguments.

```sh
python analysis/verify_acquisition.py
for comparison in scan_order variant5 continuation multiseed; do
  OPENBLAS_NUM_THREADS=1 python "extensions/$comparison/replay.py" --output "runs/$comparison"
done
python analysis/verify_acquisition.py --replayed runs
```

## Adaptation and follow-up path comparisons in v1.1.0

These analyses reuse the 36,000 previously evaluated test photographs. Each asks what an optional second capture adds after a prescribed vertical pass. The cost measure is the number of captures in offline replay.

| Analysis | Comparison on the transfer trajectories with Event Histogram |
|---|---|
| [Calibration-only adaptation](extensions/adaptation/README.md) | Directed horizontal requests on 30.10% of sources raised accuracy from 43.94% for adapted vertical alone to 46.00%. At exactly 10,800 requests per classifier state, the gain over each state's vertical baseline was 1.32 percentage points larger after Ev-TTA adaptation (paired 95% within-class interval 1.07–1.60). |
| [Choice of follow-up trajectory](extensions/path/README.md) | The same 11,076 sources received a horizontal or square follow-up with the unadapted classifier. Path-specific fitted selectors reached 43.84% and 46.69%, respectively (square minus horizontal 2.85 points, 95% interval 2.58–3.11). A single square capture reached 46.84% when the initial path was freely selectable. |
| [First 20 ms of the vertical scan](extensions/prefix/README.md) | At 10,800 requests, adding the vertical event rate to confidence increased net corrections from 434 to 516, or 0.23 points across all sources (95% interval 0.09–0.35). Transferring the numerical cutoff for the combined score requested only 11.41% of sources. |

Each linked directory gives the CPU replay commands, source-level measurements or decisions, and results for both Event Histogram and Timestamp Image. The adaptation arm used disjoint sets of 4,500 calibration photographs for unlabeled model updates and for fitting the request and switching rules. The follow-up trajectory comparison used the released, unadapted classifiers. Instructions for regenerating adapted scores from the upstream recordings and checkpoints are included with the adaptation analysis.

[Download the aggregate results for v1.1.0](https://github.com/pz1004/n-imagenet-capture-selection/releases/download/v1.1.0/capture-selection-results-v1.1.0.zip)

## Reproduce the comparisons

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

## Transfer to two further trajectories

The transfer test uses paper variants 1 and 2, with variant 1 as the first capture. The new acquisition settings cover the same 9,000 calibration and 36,000 test photographs as the original linear pair. The following commands recompute the two calibration forecasts, compare the held-out policies, reconstruct the accuracy-versus-acquisition curves, and check temperature-scaled choices and probability averaging.

```sh
python analysis/verify_chronology.py
python analysis/trajectory_transfer.py --bootstrap --output runs/trajectory_gain.json
python analysis/trajectory_sequential.py --pair old --output runs/sequential_old.csv
python analysis/trajectory_sequential.py --pair new --output runs/sequential_new.csv
python analysis/trajectory_baselines.py
```

On the new pair, the frozen Histogram selector gained 1.07 percentage points over the first scan. The forecast carried over from the original pair was +2.06 points, while the direct calibration forecast was +1.18. With a second scan requested for 30.77% of images, first-scan confidence gave 43.85% accuracy compared with 43.46% for random requests at the same rate (paired difference +0.39 points, within-class 95% interval +0.27 to +0.51).

The directed requests yielded 2.32 net additional correct classifications per 100 extra scans, compared with 1.07 for random requests at the same rate. A single training-matched square scan reached 46.84%. These comparisons count acquisitions during offline replay.

## Gain transfer and the number of target labels

The transfer breakdown measures how much the change in accuracy on discordant pairs comes from the mix of directional successes and from the fraction of each subgroup the rule selects correctly. The labeling analysis estimates how accurately the gain can be measured using fewer labeled source photographs. Its second comparison restricts labeling to photographs where the frozen selector changes the predicted class. Both approaches use recordings from both trajectories on the calibration pool.

From a clean clone, recompute the released retrospective tables with the following commands. The output directories are created by the scripts. With the original NumPy environment, the regenerated tables match the released files byte for byte. Cross-platform comparisons can use numerical tolerance for floating-point output.

```sh
python analysis/trajectory_attribution.py --output runs/trajectory_attribution.json
python analysis/label_budget.py --output runs/label_budget.csv
cmp runs/trajectory_attribution.json tables/trajectory_attribution.json
cmp runs/label_budget.csv tables/label_budget.csv
```

The label-budget estimates use NumPy. To reproduce the plot, install Matplotlib and add `--figure runs/label_budget.pdf` to the label-budget command.

The [frozen trajectory-transfer protocol](provenance/FROZEN_PROTOCOL.md) and [test release record](provenance/test_release.json) document the authors' recorded sequence of calibration, forecasting and test inference. The chronology check verifies the hashes and ordering across these files, including the eight prediction CSVs reconstructed from the combined data. The [data guide](DATA.md) maps the original file names to the public artifacts. The later repository release archives these records.

## Data and inputs

The `data/` directory holds the source assignments, paired scores and predictions, crop measurements, image-orientation features and derived comparison labels. The `tables/` directory contains the estimates and uncertainty intervals. File names, join keys, class labels, units and integrity checks are documented in the [data guide](DATA.md).

Kim et al. distribute the event recordings and original ResNet-34 checkpoints. The input inventory identifies the archives and initial classifiers. Yasuki et al. distribute the ConvNeXt-Base event teacher, whose configuration and checkpoint hashes accompany the replication. ImageNet manages access to the original photographs. [N-ImageNet project](https://82magnolia.github.io/n_imagenet/) · [Input inventory](data/input_releases.csv) · [ConvNeXt-Base release](https://github.com/snskysk/event2rgb-distillation/tree/4e18791efe2a547d9b1c2fab8e272df0777f491e) · [Replication provenance](extensions/convnext/provenance.json) · [ImageNet downloads](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php)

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
