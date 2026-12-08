# Data guide

The study tables contain predictions and measurements for physical event-camera scans of ImageNet validation photographs. Kim et al. released the N-ImageNet recordings and ResNet-34 checkpoints. Yasuki et al. released the two-channel ConvNeXt-Base event classifier used in the independent replication. The whole-image gradient measurements use the ILSVRC 2012 source photographs. [N-ImageNet project](https://82magnolia.github.io/n_imagenet/) · [ConvNeXt-Base event teacher](https://github.com/snskysk/event2rgb-distillation/tree/4e18791efe2a547d9b1c2fab8e272df0777f491e) · [ImageNet downloads](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php)

The archives linked below are hosted in the [companion data repository](https://github.com/pz1004/n-imagenet-capture-selection-data). The release numbers identify the data bundles used by each analysis.

## Block placement and acquisition deadlines in v1.16.0

The release provides per-photograph decisions, fitted-model outputs, acquisition times, paired uncertainty estimates, and scripts for the fixed-offset and equal-deadline replays. Additional downloads cover duration, event-count and scheduled-saccade controls and fifteen native-resolution N-Caltech101 checkpoints. [Results and reproduction instructions](extensions/acquisition_deadline/README.md) · [v1.16.0 release](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.16.0)

## Continued acquisition in v1.15.0

The numerical archive contains requested-item error tables, fold assignments, training records, ten new checkpoints and out-of-fold scores. The replay inputs include the original N-Caltech101 run and the N-ImageNet decisions for all candidate follow-ups. The technical companion documents additional comparisons and their chronology. [Results and replay instructions](extensions/continuation_benchmark/README.md) · [v1.15.0 release](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.15.0)

## Observation controls in v1.14.0

The release includes five N-Caltech101 checkpoints, out-of-fold logits, fold assignments, event counts, source-gradient summaries, class-specific effects and replay code. N-ImageNet materials include per-source event-rate inputs, recognition comparisons and a compact precision replay. [Reproduction instructions](extensions/observation_controls/README.md) · [v1.14.0 release](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.14.0)

## Paired second observations in v1.13.0

The archive includes the three classifiers’ calibration and test first-block logits, paired follow-up decisions, whole-image gradient measurements, request-score sensitivity and paired bootstrap draws. The N-Caltech101 materials contain source splits, the trained weights, held-out logits, predictions, event counts and the frozen reproduction protocols. [Reproduction instructions](extensions/paired_replay/README.md) · [v1.13.0 release](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.13.0)

## Same-axis and event-count controls in v1.12.0

The release supplies source-ordered logits for the new recordings, five-draw mean probabilities for thinned follow-ups, capped-input probabilities, and condition-specific ResNet normalization moments and scores. The CPU results include 72 primary between-recording contrasts, all source decisions and paired draws, 80 input-control contrasts, cutoff and label-budget tables. [Archive layout and integrity](extensions/recording_controls/README.md) · [Downloads](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.12.0)

## Chronological blocks and duration-matched follow-ups

The v1.11.0 release contains 99 numerical result files and four archives of per-photograph model scores for 60,000-event, 11.442-ms, 20-ms and hash-placed windows. The release manifest lists the array shapes and SHA-256 digests. [Block-study data and replay instructions](extensions/block_study/README.md) · [Release assets](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.11.0)

## Reference fusion and stronger-model verification

The [reference fusion analysis](extensions/reference_fusion/README.md) reuses the four reference block logit archives published in [v1.8.0](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.8.0). The seven decision tables each contain all 36,000 test sources in the frozen order. Each table gives the action-specific replacement, probability-average and confidence-selector classes, plus the first-scan request indicator. Initial and follow-up classes use the full [1,000-class mapping](data/class_map.csv). The [results archive](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.9.0/capture-selection-results-v1.9.0.zip) contains these tables, estimates, count breakdowns and paired bootstrap draws. Its checksum file is attached to the release.

The [EventCLIP replication](extensions/strong_reference/README.md) includes all source IDs, per-block predictions, completion flags and the exact request list. Download the [original-condition logits](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.9.0/eventclip-original-logits-v1.9.0.zip) for the native and 30,000-event original checks, and the [four reference-block logits](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.9.0/eventclip-reference-logits-v1.9.0.zip) for the 36,000-source replay. Extract the ZIPs at the same root as the results archive. Each pairs every array with the corresponding prediction CSV and its hash receipt. The source ID in the CSV identifies the recording at each logit row.

## Chronological ConvNeXt and window placement

The [chronological ConvNeXt comparison](extensions/convnext_continuation/) includes per-photograph outcomes, ordered requests, window completion, paired counts and both within-class and whole-class bootstrap draws, including comparisons with Event Histogram. Four source-indexed prediction tables and logit arrays are in the [chronological logits ZIP](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.7.0/convnext-continuation-logits.zip).

The [window-placement and score analysis](extensions/window_placement/) uses the earlier two Histogram request lists and follow-up conventions, together with both classifiers’ first-scan score tables. It adds the crossed comparisons, paired margin-minus-MSP intervals and calibration-only motion-axis records. The [cumulative result ZIP](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.7.0/capture-selection-results-v1.7.0.zip) collects these results and the numerical payload of v1.6.0. The [analysis source](extensions/window_placement/) includes CPU replay and raw-regeneration instructions.

## Matching images and scans

Join records on `source_id`, which combines the class synset and the ImageNet validation filename stem. The ID identifies the photograph across trajectories. Match the cohort, model and observation window before comparing predictions. In the original-scan table, use both `model_set` and `source_id` because the full checkpoints also evaluated all Mini sources.

| Cohort in the paired tables | Classes | Calibration images | Test images | Outputs per classifier |
|---|---:|---:|---:|---:|
| `mini` | 100 | 1,000 | 4,000 | 100 |
| `full` | 900 other classes | 9,000 | 36,000 | 1,000 |

Every class contributes 10 calibration and 40 test images. Within class, the split orders sources by the first 64 bits of SHA-256 of `split/` followed by the source ID. The first 10 enter calibration. All classifiers, observation windows and scan directions use the same split within a cohort. The test sources were held out from the study's cutoff calibration and selector fitting.

## Per-image measurements

These files are in `data/`. In filenames, `events30k` denotes a contiguous crop of up to 30,000 events and `time20` denotes the first 20 ms, excluding the endpoint. The classifier names are `histogram` and `timestamp`. The suffixes `_v` and `_h` denote the vertical and horizontal scans.

| Files | Contents |
|---|---|
| `source_index.csv`, `class_map.csv` | Assignments for 50,000 unique images and the mapping from synsets to zero-based class labels. In the class map, `excluded_mini` identifies the classes used in the pilot. |
| `*_pairs.csv` (8) | One row per source for each cohort, crop and model. The two directions each have a predicted class, correctness indicator, maximum softmax probability (`msp`) and difference between the two largest logits (`margin`). |
| `*_windows.csv` (4) | Full-recording and crop event counts, first and last included event times in microseconds, and zero-duration flags. Subtract the first time from the last and divide by 1,000 to obtain the crop duration in milliseconds. |
| `original_sanity_predictions.csv` | Original square-scan predictions from both classifiers for 50,000 full-model and 5,000 Mini-model sources. |
| `whole_source_features.csv`, `registration_landmarks.csv` | Whole-photograph dimensions and directional gradient energies. The orientation index is `(energy_y − energy_x) / (energy_y + energy_x + 1e−12)`. The registration file records 240 landmark attempts per direction with errors in native sensor pixels. |
| `orientation_*_discordant.csv` (4) | Held-out sources with exactly one correct scan. Rows give the observed direction, orientation bin, predictors, predicted probabilities of vertical-only correctness, and log losses from the baseline and augmented models. |
| `fusion.csv` | Classes selected by higher confidence and by averaging class probabilities for 36,000 held-out sources, using Event Histogram and up to 30,000 events. |
| `input_releases.csv` | Filenames, upstream download locations, byte counts and SHA-256 hashes for the eight event archives and four checkpoints. |

## Estimates and uncertainty

The files in `tables/` use fractions for CSV accuracy, ranking and coverage rates. Log losses are in nats per discordant image. JSON fields ending in `_pp` are percentage points. Blank cells mark inapplicable or unestimated quantities.

| Files | What to read |
|---|---|
| `original_sanity.csv`, `crop_summary.csv` | Original-scan accuracy alongside the published full benchmark or Mini release logs, and distributions of event counts and observed crop durations. |
| `joint_correctness.csv`, `ranking.csv`, `selection.csv` | Joint outcomes, directional ranking and selection accuracy. Ranking compares confidence only where one scan is correct, gives ties half credit and averages the two directional rates equally. Selection uses every test source, breaks ties in favor of vertical and counts rescues and losses against always choosing vertical. |
| `transfer.csv` | Cutoffs targeting 70% calibration coverage, then coverage, error among accepted images and error transitions in both transfer directions. Scores equal to the source cutoff are accepted. Numerator and denominator columns identify each rate's population. |
| `registration.csv`, `orientation_activity.csv` | Registration outcomes by direction and the calibration-set association of orientation with the log vertical-to-horizontal event-count ratio. |
| `orientation.csv`, `orientation_coefficients.csv`, `orientation_assignment.csv`, `orientation_quintiles.csv`, `orientation_bootstrap_draws.csv` | Held-out model comparisons, fitted coefficients, within-class reassignment control, results by orientation quintile, and 2,000 paired bootstrap draws for each crop and model. Positive loss reduction favors adding orientation. |
| `capture_policies.json`, `fusion.json`, `paired_intervals.json` | Fitted switching thresholds, square-scan and probability-averaging comparisons, paired contrasts for cutoff transfer and selection, whole-class intervals and a conditional permutation test for ranking. |

In `selection.csv`, each policy row has its own estimate, confidence limits and correct or net count, while every row for the same crop and model repeats the higher-MSP selector's `rescues` and `harms` relative to always choosing vertical and its `ties_to_vertical` count.

## Acquisition-transfer files

Paper variants 1 and 2 are the new vertical (8.33 Hz, 4.5 mm) and horizontal (5 Hz, 3 mm) trajectories. Variants 3 and 4 formed the original 5 Hz, 6 mm linear pair. The horizontal same-axis comparison takes variant 2 first and variant 4 second.

| Files | Contents |
|---|---|
| `data/variant{1,2}_{events30k,time20}.csv.gz` | Each of the four files contains both checkpoints and both splits for one acquisition and observation window. Join by source ID. Each record gives the true class, split, crop metadata, predicted class, raw maximum softmax probability and logit margin for each checkpoint. |
| `data/trajectory_baseline_decisions.csv.gz` | The 36,000 test sources for each combination of pair, window and checkpoint. Each row contains both raw and temperature-scaled probabilities for the predicted class, the two predicted classes, the raw and scaled selections, and the class predicted by probability averaging. |
| `tables/trajectory_forecast.json`, `trajectory_forecast_draws.npz`, `trajectory_forecast_receipt.json` | Calibration forecasts, paired bootstrap replicates, and the timestamped receipt recorded before evaluating the held-out conditions. The SHA-256 values for the forecast file and draws in the receipt verify the corresponding files here. |
| `tables/trajectory_gains.json`, `trajectory_baselines.json` | Paired policy gains, directional counts, forecast errors, score fusion, calibration diagnostics and the fixed-axis amplitude comparison. The matched differences in policy effects between acquisition pairs appear in `trajectory_effect_changes.json`. In the gain table, forecast error equals forecast minus observed gain. |
| `tables/trajectory_rescans_{old,new}.csv` | Costs and accuracy at 0%, 10%, 30%, 50% and 100% nominal second-scan requests. `old_frozen` transports a numerical first-scan cutoff. `target_local` estimates it on local calibration sources and refits it for each calibration resample. `within` and `class` limits are paired 95% percentile intervals. The random-request expected accuracy uses the same realized mean scan count and frozen terminal decision. |

The shared tables suffice for recomputing the two forecasts, held-out decision counts, policy contrasts, calibration bins, and acquisition-budget curves. Multiclass temperature refitting, negative log likelihood and probability-vector averaging require 1,000 logits per scan. The regeneration scripts calculate these from the authors’ event archives and checkpoints.

## Transfer breakdown, label budgets and timing records

`tables/trajectory_attribution.json` contains changes in the mix of directional successes, the two conditional success rates, and the corresponding midpoint-weighted contributions to the change in discordant accuracy. The same file reports additional correct classifications per 100 second scans, their paired intervals and the fraction of the always-two gain recovered. `tables/label_budget.csv` gives the annotation budget and error summaries for each checkpoint at 30,000 events. The central 95% range across sampled calibration subsets describes variation among choices from the available pool. For the class-balanced design, the separate containment fraction counts subsets whose entire two-sample 95% error interval fits inside one percentage point of zero.

The provenance directory contains byte-preserved originals from the transfer experiment. The following table maps paths recorded in those receipts to the released copies. Historical paths are relative to the trajectory-transfer analysis unless they begin with an explicit study directory.

| Original artifact | Released location |
|---|---|
| `FROZEN_PROTOCOL.md`, `protocol_receipt.json`, `test_release.json` | Same filenames in `provenance/` |
| `acquisition/input_checks.json`, `acquisition/new_parity.json`, `acquisition/inference_verification.json` | Same filenames in `provenance/` |
| `results/gain/sealed_forecast_verification.json` | `provenance/sealed_forecast_verification.json` |
| `outputs/{split}/{variant}/run.json` | `provenance/{variant}_{split}.json` |
| `forecast_receipt.json`, `results/gain/forecast.json`, `results/gain/forecast_draws.npz` | `tables/trajectory_forecast_receipt.json`, `tables/trajectory_forecast.json`, `tables/trajectory_forecast_draws.npz` |
| `outputs/{split}/{variant}/{window}/predictions.csv` | Retain the header and matching split rows in `data/{variant}_{window}.csv.gz` |
| `manuscript-mva/verification/revised_policy.json`, `full-confirmation/checks/class_map.csv` | `tables/capture_policies.json`, `data/class_map.csv` |

The protocol receipt also contains checksums of earlier working files. The public code implements the replay using the released measurements. Each run record carries the original float32 logit-array checksums. Those arrays can be regenerated with the upstream inputs as described in the README. The 9,000 calibration and 36,000 test prediction rows for each variant and window reproduce the individual CSV hashes in the run records.

## Adaptation, follow-up paths and first-scan event rate

All three extensions join records using the existing `source_id` and class label. Keep the trajectory pair, representation and model state with each result. In the tables, a gain over vertical is the change in accuracy across **all 36,000 test sources**. A yield per 100 extra scans uses the smaller number of requested sources as its denominator.

| Directory | Measurements and comparisons |
|---|---|
| [Adaptation](extensions/adaptation/README.md) | Source-keyed predictions and confidence for the recalibration and calibration-only Ev-TTA arms, fitted request and switching rules, and comparisons to the released model fitted with the same policy-calibration allowance. Includes exact-quota comparisons and the directional breakdown on pairs with one correct scan. |
| [Follow-up path](extensions/path/README.md) | Square-scan scores and derived fusion classes supplement the original linear records. A fixed vertical request mask permits a paired comparison of horizontal and square follow-ups under each terminal rule. |
| [First-scan prefix](extensions/prefix/README.md) | The vertical event count in the first 20 ms and the vertical prediction score supply the request features. Results include fitted rules, per-source decisions at a fixed quota and at a transferred cutoff, and switching thresholds fitted on matching 20-ms reference windows. |

The adaptation comparison conditions on frozen classifier states and policy fits. An exact quota fixes the number of requests but can select different source IDs across classifier states. The path comparison holds both the number and identity of requested sources fixed across alternative paths. The released derived measurements support CPU evaluation. To regenerate full score vectors from individual captures, obtain the event recordings and classifier checkpoints from the upstream providers.

## Acquisition comparisons and five adaptation runs

Each v1.2.0 extension supplies a compressed NumPy score table and source-level decisions. Load a table with `np.load(path, allow_pickle=False)` and inspect its `files` attribute. Source IDs use the same synset/filename-stem convention as `data/source_index.csv`. The calibration and test arrays each follow the frozen class and within-class hash order. Each replay checks that order and its labels against the public source manifest.

| Extension | Inputs | Output unit |
|---|---|---|
| [Scan order](extensions/scan_order/README.md) | First and second classes, maximum softmax probability and hash-window duration on original square and transfer vertical/horizontal | Source and order, with confidence and learned-gain requests |
| [Variant 5](extensions/variant5/README.md) | Two released classifiers on reference vertical, reference horizontal and both square diagonals | Source, model, request rule and follow-up path |
| [Continuation](extensions/continuation/README.md) | Prefix and subsequent-block classes, scores, completeness, event counts, observed spans and averaged-probability classes | Source, request and action, including incomplete requests |
| [Five runs](extensions/multiseed/README.md) | Released and five adapted classifiers on the same 4,500 policy calibration and 36,000 evaluation sources; reference linear paths supply calibration rows | Source, seed, scan order and selector fit |

The included score tables and average-probability classes suffice for CPU policy refitting and both uncertainty analyses. The original event archives and pretrained checkpoints are distributed by the [N-ImageNet authors](https://82magnolia.github.io/n_imagenet/). Follow the [released-model regeneration instructions](regeneration/capture_windows.md) and [five-seed adaptation instructions](extensions/multiseed/RAW_REGENERATION.md) to generate logits from those upstream inputs.

## Adapted continuation, DiST and fusion

The source IDs in all three extensions join to `data/source_index.csv`. The adapted comparison uses 4,500 labeled policy-calibration photographs disjoint from the 4,500 sources reserved for adaptation. DiST also reports the 9,000-source policy fit. The fusion rules use the 9,000 transfer calibration pairs and retain all 1,000 classifier outputs.

| Directory | Released measurements and inference inputs |
|---|---|
| [Adapted continuation](extensions/adapted_continuation/README.md) | Per-source chronological predictions, confidence scores and completion information for the released and five adapted states, with the resulting requests, decisions and bootstrap draws. The regeneration instructions describe how to recompute the chronological scores from the original recordings. |
| [DiST](extensions/dist/README.md) | Per-source measurements from the original square, reference vertical and horizontal, and transfer vertical and horizontal recordings. Results cover the original-condition check, ranking, gain and chronological follow-up comparisons. The provenance record identifies the upstream classifier and input implementation. |
| [Fusion](extensions/fusion/README.md) | Per-source test decisions, request indicators, fitted-rule results and uncertainty estimates. The [logit archive](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.3.0/fusion-transfer-logits.zip) contains the two transfer trajectories for both calibration and test. These arrays are sufficient to refit the product and stacking models. |

The [v1.3.0 results ZIP](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.3.0/capture-selection-results-v1.3.0.zip) collects the three extensions’ numerical summaries. The per-source files and replay programs are included in this code repository. The [N-ImageNet project](https://82magnolia.github.io/n_imagenet/) distributes the raw event recordings and pretrained classifiers.

## Directed versus random requests

The [v1.4.0 analysis](extensions/request_allocation/README.md) reuses the chronological [scores](extensions/adapted_continuation/inputs/scores.npz) and [per-source decisions](extensions/adapted_continuation/results/decisions.csv.gz). Its [results](extensions/request_allocation/results/allocation.json) give the directed and expected uniform horizontal-minus-continuation contrasts, their paired difference, and two percentile intervals for each metric. Each [within-class](extensions/request_allocation/results/bootstrap_within.npy) and [whole-class](extensions/request_allocation/results/bootstrap_class.npy) draw array has axes for 2,000 draws, seven state summaries and three metrics, in the order listed in the results file. The seven summaries comprise the released model, five individual adaptations and their five-run mean. The [verification record](extensions/request_allocation/results/verification.json) includes file hashes and checks using the archived decisions and independent fits. The numerical summaries are also available in the [v1.4.0 results ZIP](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.4.0/capture-selection-results-v1.4.0.zip).

## ConvNeXt-Base square requests

The [v1.5.0 extension](extensions/convnext/README.md) supplies the [decision on each test photograph](extensions/convnext/results/decisions.csv.gz), [paired estimates](extensions/convnext/results/comparison.json), [within-class draws](extensions/convnext/results/bootstrap_within.npy), [whole-class draws](extensions/convnext/results/bootstrap_whole_class.npy) and [original-condition gate](extensions/convnext/original_gate.json). The [separate logit bundle](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.5.0/convnext-base-logits.zip) contains all 140,000 prediction rows and their 1,000-class logit vectors across the original square, reference vertical and 6-mm square recordings. The CSVs identify each recording, crop and split. Only the 36,000 test photographs entered the request comparison.

## Reference continuation and request budgets

The [reference continuation analysis](extensions/reference_continuation/README.md) includes the source-level decisions for two window conventions, the counts of outcomes specific to each follow-up, paired estimates and both designs’ bootstrap draws. Its primary comparison uses the same 10,800 initial-vertical-prefix requests for the next vertical block, the matched horizontal prefix and the 6-mm square prefix. The sensitivity comparison keeps the original hash-placed vertical requests. Both use the frozen 36,000 test photographs. The [reference continuation logits](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.6.0/reference-continuation-logits.zip) contain the predictions, aligned 1,000-class outputs and crop information for five window sets. An incomplete follow-up is identified explicitly and retains the first prediction.

The [budget curves](extensions/square_budgets/README.md) cover 101 exact quotas. Released tables include the per-source scores, fitted Histogram model, 30% comparisons and bootstrap draws. The [Histogram budget logits](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.6.0/histogram-square-budget-logits.zip) cover 9,000 calibration and 36,000 test photographs for each of the reference vertical and 6-mm square recordings. For ConvNeXt-Base, use the [v1.5.0 logits](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.5.0/convnext-base-logits.zip). The [cumulative numerical summary](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.6.0/capture-selection-results-v1.6.0.zip) and both current logit bundles accompany [v1.6.0](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.6.0). Upstream providers distribute the original event recordings and checkpoints.

## Reference adaptation and calibration forecasts

The [reference adaptation extension](extensions/reference_adaptation/README.md) contains chronological source/block predictions, 15 condition-specific batch-normalization states, request lists and protocols, sealed forecasts, source-level terminal decisions and both bootstrap designs. The two disjoint calibration subsets each contain 4,500 photographs. All classifiers use the same 36,000 test photographs. The [standalone table](extensions/reference_adaptation/results/histogram/standalone_recording_conditions.csv) reports observation windows and eligible populations for comparisons across study conditions.

The [self-contained CPU result archive](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.8.0/capture-selection-results-v1.8.0.zip) includes the frozen split and prior records needed to reproduce the new estimates. The four [release assets](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.8.0) named reference-first, reference-continue, reference-horizontal and reference-square supply full 1,000-way logits. Extract them alongside the CPU replay. Source CSV rows index each array, and the stage receipts pin their SHA-256 digests.

## File integrity

`data_manifest.csv` lists the relative path, size in bytes and SHA-256 digest of each released data, table and provenance file, through the calibration and reference-fusion extensions. Subsequent releases provide file-level SHA-256 manifests with their assets. On Linux, run the following in the repository root to check every digest.

```sh
awk -F, 'NR > 1 {print $3 "  " $1}' data_manifest.csv | sha256sum --check
```
