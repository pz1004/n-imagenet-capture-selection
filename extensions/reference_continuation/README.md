# Is a change of scan path worth a second block of events?

The reference vertical prefix classified 13,767 of 36,000 evaluation photographs correctly (38.24%). The 10,800 lowest-confidence prefixes received a second observation. Taking the next vertical block yielded 14,326 correct (39.79%), and taking the first block of a separate 6-mm-diagonal square recording yielded 14,304 (39.73%). The square-minus-continuation difference was −0.06 percentage points, with a 95% percentile interval of −0.31 to +0.18 within classes and −0.43 to +0.35 across whole classes. Only the square was correct on 1,133 requests and only continuation was correct on 1,155. Among errors on the first scan, the two options rescued 473 in common, the square alone rescued 918, and continuation alone rescued 831. [Paired correctness counts](results/paired_outcomes.json) · [All estimates and intervals](results/comparison.json)

The first vertical prefix starts at event zero and includes up to 30,000 events. Each attempted follow-up requires a full block of 30,000. A short follow-up still counts toward the budget and leaves the first prediction in place. In the separate source-hashed comparison, continuation begins at the end of the first hashed crop. The square uses the earlier policy's hash-placed crop, including shortened square crops. The two vertical request lists share 6,145 photographs. Both comparisons replay recorded streams offline. [Frozen protocol](PROTOCOL.md) · [Input and inference records](provenance.json)

## Replay the decisions and uncertainty

Run these commands from the repository root with Python 3.11 or later.

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python extensions/reference_continuation/replay.py
```

The replay reconstructs both quotas, checks the source index and earlier requests, and recomputes counts, estimates and percentile intervals. The two compressed decision tables provide one row per photograph. For each path, they give completion, the predicted class if requested (including fallback), and the final class under the quota. Each NumPy file contains 2,000 paired draws for one window convention and resampling design. Column names are in `comparison.json`. For the common-completion sensitivity, the quota is assigned on all sampled photographs before restriction. The replay expands drawn photographs, reranks each sample and checks every draw against the archived frequency-weighted implementation. Use `--points-only` for a quick check. [Independent verification record](results/verification.json)

The reference logits asset has five directories: `first`, `continue`, `hash_continue`, `horizontal`, and `square`. Each contains a float32 array with 36,000 rows and 1,000 classes, and a source-indexed CSV recording half-open event boundaries. An incomplete required follow-up has an all-NaN vector, predicted class −1 and blank confidence. The second asset supplies the hash-placed first and square windows. Extract each ZIP into a separate directory. [Reference windows](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.6.0/reference-continuation-logits.zip) · [Hash-placed Histogram windows](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.6.0/histogram-square-budget-logits.zip)

```sh
unzip -q reference-continuation-logits.zip -d runs/reference-logits
unzip -q histogram-square-budget-logits.zip -d runs/histogram-budgets
OPENBLAS_NUM_THREADS=1 python extensions/reference_continuation/replay.py \
  --logits runs/reference-logits --histogram-logits runs/histogram-budgets
```

## Regenerate predictions from raw recordings

Use the official full Event Histogram ResNet-34 checkpoint and the reference vertical (release mode 6), horizontal (mode 7) and square (mode 3) ZIPs. Their digests are checked before inference. To regenerate one path, use a new destination directory as shown below. The modes `first`, `continue` and `hash_continue` use the vertical archive. Modes `horizontal` and `square` use their corresponding archives. The commands for the source-hashed crops appear in the [budget analysis](../square_budgets/README.md). [Source archives and checkpoint](../../data/input_releases.csv)

```sh
python -m pip install -r regeneration/requirements.txt
python extensions/reference_continuation/regenerate.py continue \
  --archive inputs/events/extracted_val_mode_6.zip \
  --weights inputs/histogram.tar --output runs/reference-raw/continue
```

Inference uses batches of 32 in archive order. Use `--source-id` to export one photograph from its original batch. Precision can vary with hardware, software and batch size. The distributed captures are model outputs. Download the event recordings from their original source.
