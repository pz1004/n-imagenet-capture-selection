# Event-count and BatchNorm controls

This vertical-start offline replay asks whether a 6-mm square follow-up and a continued vertical observation yield different cohort accuracies under a common time budget. The experiment uses the same 36,000 held-out N-ImageNet photographs and 900 classes as the earlier block replay. Points are percentage points over the full cohort. Replacement accepts a complete follow-up, and averaging combines the two class-probability vectors. An incomplete follow-up uses the first prediction. The lowest first-block maximum probabilities identify the 10,800 directed requests. Uniform requests enter the expectation with probability 0.30 per photograph. [All contrasts](results/all_contrasts.csv) · [Frozen specification](../spec/PROTOCOL.md)

**Count matching.** At 11.442 ms and 20 ms, the longer of two complete follow-ups is thinned to the shorter count, uniformly without replacement, preserving chronological order. Its class probabilities are averaged across five draws. The first block, its request score and the shorter follow-up retain their original values. PCG64 uses the first eight big-endian bytes of SHA-256 of `count-control/{control}/{budget}/{arm}/{seed}/{source_id}`. The control string is `match`, budget is in microseconds, and seeds range from 1 to 5. If a follow-up is missing, the available arm remains unchanged. Both follow-ups were available for 36,000 photographs at 11.442 ms and 35,998 at 20 ms.

**30,000-event cap.** At 20 ms, each first, continued and square block is independently thinned to at most 30,000 events using the separate `cap` salt and seed 1. The capped first block determines the new request order. Before capping, 1,952 first, 1,599 complete continued and 1,756 square blocks had fewer than 30,000 events. Every capped EventCLIP block uses a single view. Thinning changes local timestamp neighborhoods in both DiST encoders.

**BatchNorm.** For each released ResNet-34, 4,500 unlabeled adaptation photographs provide vertical and square 20-ms prefix batches. The adaptation split takes the first five calibration photographs per class in the original split order. Batches of 20 follow SHA-256 order of `bn-order/{source_id}`. Each of the 225 batches updates the per-condition cumulative running mean and variance with frozen weights and affine parameters. The two vertical blocks share one fit. The square block uses its own fit. The first calibrated prediction determines directed requests. ConvNeXt and EventCLIP use layer normalization.

At 20 ms, matching the follow-up event counts reduced the two convolutional classifiers' square-minus-continuation differences. The directed histogram intervals included zero. The ConvNeXt and EventCLIP intervals remained above zero for both decision rules. The table reports percentage-point differences over all 36,000 photographs with paired 95% whole-class intervals.

| Classifier | Matched counts, replacement | Matched counts, probability average |
| --- | --- | --- |
| R34-Hist | +0.28 [−0.11, +0.65] | +0.29 [−0.06, +0.64] |
| CNX-DiST | +0.48 [+0.14, +0.80] | +0.56 [+0.23, +0.87] |
| EventCLIP | +0.84 [+0.46, +1.25] | +0.94 [+0.58, +1.32] |

## Replay on CPU

Use Python 3.11 or later and NumPy. These commands run from the repository root. With the released decision tables, the verifier reconstructs all 80 contrasts and their paired changes relative to the original blocks. With the flag below, it also recalculates all 2,000 whole-class draws. A second check materializes the sampled sources on five draws per decision table.

```sh
C=extensions/recording_controls/count
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COUNT_RESULTS="$PWD/$C/results" python "$C/verify_outputs.py" --all-draws
```

For replay from released probabilities and logits, unpack the two v1.11.0 time-window score archives into one directory with `time11442/` and `time20000/`. Unpack the recording-control score archives into a second directory with a `count/` subdirectory. Direct output to a fresh directory. The program verifies each source table and score digest, joins recordings by source ID, reranks requests in each whole-class draw and writes per-source decisions, intervals, paired changes and absolute policy accuracies. Derive uncertainty for a change by differencing paired draws. [Original time-window assets](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.11.0)

```sh
export BLOCK_STUDY_SCRATCH="$PWD/runs/block-study"
export RECORDING_CONTROL_SCORES="$PWD/runs/recording-controls/count"
export COUNT_RESULTS="$PWD/runs/recording-controls/replay-count"
python "$C/analyze.py"
python "$C/verify_outputs.py" --all-draws
```

Each `cap_*` or `match_*` directory has source-indexed float32 class probabilities for the changed inputs alone. Original probabilities for the other inputs come from the v1.11.0 time windows. The three BN moments files per condition contain only running buffers. The BN subdirectories hold source-indexed logits for the recalibrated networks and the two additional raw ResNet comparators. Unevaluated required follow-ups have NaN logits. Results in `draws_*.npy` have four columns in order: directed replacement, directed averaging, uniform replacement and uniform averaging.

## Regenerate from event archives and released networks

Follow the [block inference setup](../../block_study/blocks/REGENERATION.md) for CUDA, the original vertical and 6-mm square archives, the two convolutional encoders and EventCLIP sources and weights. Set `NIMAGENET_SRC` to the [N-ImageNet source checkout](https://github.com/82magnolia/n_imagenet) at commit `6815335a35b5bdf65623b3e6b1acbe3fe74b2e33`, `TIMESTAMP_WEIGHTS` to the released Timestamp Image checkpoint, and `R34_DIST_WEIGHTS` to the [released ResNet-34 DiST checkpoint](../../dist/README.md). File identities are in the [input registry](../../../data/input_releases.csv) and [DiST provenance](../../dist/provenance.json). Use the same two time-window baseline directories as above. For a fresh inference run, set `RECORDING_CONTROL_SCORES` to an empty destination.

```sh
python "$C/verify_inputs.py"
python "$C/counts.py"
python "$C/batchnorm.py"
python "$C/replay_sample.py"
python "$C/verify_moments.py"
```

Input verification checks archive and split hashes, completion counts, the adaptation/test split, and the three ResNet encodings against the authors' loader. The two score checks rebuild sampled probability vectors from the event stream and sample held-out logits from the published BN moments. The five thinning draws and BN fits are held fixed in the reported class intervals.
