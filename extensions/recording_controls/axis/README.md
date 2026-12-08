# Same-axis recording comparisons

Each of 36,000 photographs has recordings under both a reference linear motion and another motion on the same axis. The cohort accuracy contrast after a vertical start compares the 6-mm square with alternate vertical (variant 1, 8.33 Hz, 4.5 mm). After a horizontal start it compares reference vertical with alternate horizontal (variant 2, 5 Hz, 3 mm). The reference linear motions use 5 Hz and 6 mm. Each pair shares its starting block and requests. Each classifier either replaces its prediction or averages class probabilities after a complete second block. A failed follow-up consumes the request and retains the first class. The alternate recordings also change frequency or amplitude, limiting attribution to a particular aspect of motion.

[All 72 primary contrasts](results/primary_contrasts.csv) · [Gains over stopping and continuing](results/all_contrasts.csv) · [Completions](results/completion.csv)

## Reproduce from source decisions

From the repository root, these commands verify every point estimate and percentile interval, reranking the directed requests in each of 2,000 paired whole-class draws and comparing every draw to the archived value. NumPy is sufficient. The second command independently constructs 12 bootstrap cohorts per source table by materializing repeated classes and reranking all photographs. The 18 compressed files under `results/` contain the photograph identifiers, labels, starting scores and classes, candidate decisions, completion indicators and paired draws. Intervals use the 2.5th and 97.5th percentiles; all effects are percentage points across 36,000 photographs. The random allocation is the analytical expectation at the same 30% budget. Each pair of classes in the action arrays gives replacement followed by averaging.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python extensions/recording_controls/axis/replay.py
python extensions/recording_controls/axis/check_class_draws.py
```

## Recalculate from scores

Extract the four same-axis score ZIPs into one directory, preserving `axis/{variant1,variant2,horizontal,horizontal_continue}/{window}/`. Each window contains its source table, inference receipt, one float32 matrix per model, and native multiview probabilities for EventCLIP. Set `RECORDING_CONTROL_SCRATCH` to the directory containing `axis/`. Extract the [v1.11.0 11.442-ms and 20-ms scores](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.11.0) and set `BLOCK_STUDY_SCRATCH` to their common root. For the 30,000-event starting logits, follow the [starting-trajectory instructions](../../budget_starts/README.md) using the first and horizontal reference logits and horizontal short-prefix supplement. The earlier class predictions for comparison actions are included in the code repository.

```sh
export RECORDING_CONTROL_AXIS_RESULTS="$PWD/runs/axis-replay"
python extensions/recording_controls/axis/analyze_axis.py --with-timed-h-cont
python extensions/recording_controls/axis/replay.py --results "$RECORDING_CONTROL_AXIS_RESULTS"
```

An existing first/horizontal reference directory can be supplied through `HISTOGRAM_REFERENCE`, `CONVNEXT_REFERENCE` or `EVENTCLIP_REFERENCE` (each directory contains a subdirectory per action). `STARTING_TRAJECTORY_LOGITS` overrides `extensions/budget_starts/outputs/` for the previous 30,000-event horizontal short prefix.

## Recalculate scores from recordings

Set up the fixed models and verified CPU event encoders following the [raw-data regeneration instructions](../../block_study/blocks/REGENERATION.md). Place the original [N-ImageNet archives](../../../data/input_releases.csv) for modes 1, 5 and 7 in `NIMAGENET_ARCHIVE_DIR`. Set `RECORDING_CONTROL_SCRATCH` to an empty output directory for a new run. The inference program checks the archived input digests and four checkpoint digests. It writes a receipt after completing each condition and budget.

```sh
python extensions/recording_controls/axis/infer_axis.py
AXIS_BATCH=16 python extensions/recording_controls/axis/infer_axis.py horizontal_continue --windows time20000 time11442
python extensions/recording_controls/axis/check_scores.py --hash-archives
```

The original batch size was 24 for prefixes and 16 for horizontal continuation. The score check compares the first and middle native batches of every available condition and budget against the saved matrices. Where present, it also checks the original batches containing the first incomplete block and the first multiview block. The count windows include up to 30,000 events. The time windows span 11,442 or 20,000 µs, with each recording's first event as time origin and an open right boundary. The analysis treats the published results and the controls as observations on the same photographs.
