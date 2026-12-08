# Event blocks and the value of a second scan

This exploratory offline replay compares continuing a vertical N-ImageNet recording with taking the prefix of a separate 6-mm-diagonal square recording of the same photograph. The vertical first block sets the request order for each classifier and observation window. The 10,800 lowest-confidence photographs receive follow-ups among 36,000 previously evaluated photographs from 900 classes. A short first block remains usable. An incomplete requested follow-up consumes its request and retains the first classification.

At 30,000 events, all six paired 95% intervals for square minus continuation fell within ±0.7 percentage points. At 20 ms, switching to square improved cohort accuracy with both decision rules. The table gives percentage-point gains and paired whole-class intervals. The interval for an effect at 20 ms differs from the interval for the change between 11.442 and 20 ms. Only EventCLIP had a positive lower bound for the latter under either rule. The recordings identify elapsed time and event counts but do not identify where the motor was on the square path. [Window results](blocks/results/robustness.csv) · [Paired differences between durations](blocks/results/time_increment.csv)

| Classifier | Replace the vertical prediction | Average the class probabilities |
| --- | --- | --- |
| R34-Hist | +0.44 [0.05, 0.81] | +0.46 [0.11, 0.84] |
| CNX-DiST | +1.14 [0.76, 1.49] | +1.11 [0.75, 1.43] |
| EventCLIP | +0.78 [0.39, 1.18] | +0.79 [0.43, 1.17] |

Of the block sizes examined, 30,000 events was the largest for which at least 95% of requested continuations were complete on each original request list. The 60,000-event analysis therefore includes both an intention-to-request estimate and a sensitivity restricted to 24,655 photographs with two complete follow-ups. [Coverage](blocks/results/coverage.csv) · [Complete-pair sensitivity](blocks/results/matched_60000.csv) · [Analysis protocol](PROTOCOL.md)

## Release files

The tag contains the analysis code, the numerical results, and the per-photograph decisions. The [results ZIP](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.11.0/block-study-results.zip) also distributes the 99 numerical output files under their repository paths. The four score ZIPs below contain the 31 new float32 logit matrices (36,000 rows by 1,000 classes), paired row metadata and native EventCLIP probabilities. Extract all four into one directory. The archives use subdirectories named `events60000`, `time11442`, `time20000` and `hash30000`. File sizes, shapes and SHA-256 digests are listed in the [manifest](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.11.0/block-study-manifest.json) and [archive checksums](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.11.0/SHA256SUMS.txt).

| Score archive | Contents |
| --- | --- |
| [60,000 events](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.11.0/block-study-events60000-scores.zip) | First vertical block, next vertical block, first square block |
| [11.442 ms](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.11.0/block-study-time11442-scores.zip) | Windows matched to the median elapsed span of the 30,000-event vertical prefix |
| [20 ms](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.11.0/block-study-time20000-scores.zip) | The same three actions at the longer duration |
| [Hash-placed windows](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.11.0/block-study-hash30000-scores.zip) | EventCLIP for all three actions and CNX-DiST for continuation. The original ConvNeXt first- and square-scan predictions are already in the [backbone replication](../convnext/results/decisions.csv.gz). |

The local row order for each logit matrix is in the adjacent `sources.csv`. Join different scans or windows using `source_id`. The table gives the true label, event offsets, timestamps, completion and evaluation flags, and the number of native EventCLIP views. Unevaluated follow-ups have NaN logits. For multi-view blocks, use the native mean probabilities indexed by `row` in `native_multiview.npz`. The original 30,000-event decisions come from the [v1.10.0 starting-trajectory replay](../budget_starts/README.md). N-ImageNet event recordings and model weights are distributed by the [upstream projects](../../data/input_releases.csv). [Raw-data regeneration](blocks/REGENERATION.md)

## Reproduce the analyses

Run from the repository root with Python 3.11 or later in a dedicated checkout. The following CPU commands read the released decisions. They recompute the request lists, all 48 point estimates and 95% intervals, the four example selections, joint correctness counts, class contributions, logistic fits on the original sample and the first 20 refitted bootstrap draws per classifier. Add `--bootstrap` to the first verification command to recompute all 2,000 whole-class draws for each window and classifier.

```sh
B=extensions/block_study
python -m pip install -r "$B/requirements.txt"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$B/blocks/validate.py"
python "$B/orientation/examples.py"
python "$B/orientation/verify.py"
python "$B/orientation/audit_selector.py"
python "$B/mechanism/verify.py"
```

The following commands regenerate the secondary results alongside the released files. `selector.py run` refits scaling and L2 logistic regression after reranking the requests in each class resample. The fits use 1,350 directed requests among 4,500 disjoint policy-calibration photographs. Evaluation uses each classifier’s 10,800 directed test requests. The six inputs are first-block maximum probability, entropy, top-two margin, elapsed time, event rate and orientation index. Against the better fixed action on the test requests, R34-Hist gained 0.55 cohort percentage points [0.09, 0.67]. The CNX-DiST and EventCLIP intervals included zero. [R34-Hist](orientation/results/selector_R34-Hist.json) · [CNX-DiST](orientation/results/selector_CNX-DiST.json) · [EventCLIP](orientation/results/selector_EventCLIP.json)

```sh
python "$B/blocks/matched.py"
python "$B/blocks/increments.py"
python "$B/orientation/paired_orientation.py"
python "$B/orientation/selector.py" run
python "$B/mechanism/measures.py"
python "$B/mechanism/forecast.py"
python "$B/mechanism/diversity_intervals.py"
python "$B/mechanism/plot.py"
```

The paired orientation comparisons use unsigned 3×3 Sobel gradient energies on the native count images. They require complete blocks with a finite orientation index and positive elapsed time. Source rows record both energies, active pixels, event count and duration. The [paired summaries](orientation/results/paired_orientation.json) use square minus each linear scan on the same photograph. To reconstruct the underlying source tables, compile `orientation/gradient.cc` as `gradient.so` and run `blocks/audit.py` with the raw archives. The audit resumes from already saved source tables. To regenerate the deterministic example images, run `orientation/examples.py --archives "$NIMAGENET_ARCHIVE_DIR" --class-names "$EVENTCLIP/datasets/files/CLIP-IN_ClassNames.txt"`. The [selection receipt](orientation/results/examples.json) lists case counts, identifiers and predictions.

The [joint error tables](mechanism/results/joint_correctness.csv) give Yule’s Q and the double-fault rate over complete first/follow-up pairs. [Paired intervals](mechanism/results/diversity_intervals.csv) include a restriction requiring both proposed follow-ups to be complete. [Class differences](mechanism/results/class_distribution.csv) count the net contributions from the actual request list within each class’s 40 photographs. [Costs](mechanism/results/cost.csv) give extra correct decisions per 100 requests, first and follow-up recorded spans, and the effect of a hypothetical 10-ms switch delay. [Label-budget forecasts](mechanism/results/label_budget.csv) use 338, 675, 1,013 or all 1,350 calibration requests, nested by hash priority.

To reconstruct classifications directly from the four score archives, set `BLOCK_STUDY_SCRATCH` to their common extraction directory. Time windows use the first timestamp as their origin and exclude their right endpoint. Rows that end in a reversed timestamp are truncated at the last uninterrupted tick for timing. The inference receipts contain input identities and file hashes. The two paired decisions are replacement and arithmetic averaging. The four columns in each `draws_*.npy` are directed replacement, directed averaging, uniform replacement and uniform averaging.

```sh
python "$B/blocks/config.py"
python "$B/blocks/summarize.py"
python "$B/blocks/validate.py" --metadata --bootstrap
python "$B/blocks/crossing.py"
python "$B/blocks/cross_table.py"
python "$B/blocks/view_counts.py"
```

`blocks/anchor_draws.py` compares the 24,000 original 30,000-event bootstrap values against v1.10.0. Extract the [v1.10.0 results ZIP](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.10.0/capture-selection-results-v1.10.0.zip) at the repository root before running it. To rebuild the selector inputs from the earlier 30,000-event score archives, use the [calibrated-reference preparation steps](../calibrated_reference/README.md) to populate `extensions/calibrated_reference/inputs/` and build `likelihood.so`, then run `python "$B/orientation/selector.py" prepare`.
