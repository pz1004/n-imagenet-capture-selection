# Continuing or changing scan trajectory with ConvNeXt-Base

Starting from 47.06% correct on the initial vertical block, ConvNeXt-Base reached 48.28% with vertical continuation, 46.30% with horizontal, and 48.47% with the square. The 6-mm square minus continuation gave +0.19 percentage points across all 36,000 photographs (whole-class 95% interval −0.16 to +0.54). The square alone was correct on 1,187 requests and continuation alone on 1,119. Horizontal trailed continuation by 1.99 points on ConvNeXt. Directing requests shifted its square-minus-continuation contrast toward the square by 0.67 points versus uniform allocation (whole-class interval +0.44 to +0.91). The corresponding Event Histogram difference was −0.06 points. Subtracting the Histogram contrast from the ConvNeXt contrast on paired photographs gave +0.25 points (−0.13 to +0.62). Each classifier used its own 10,800 least-confident initial vertical observations. Their request lists shared 5,408 photographs. [Per-source decisions](results/prefix_decisions.csv.gz) · [Paired estimates](results/comparison.json) · [Exclusive correctness counts](results/paired_outcomes.json)

The study used the released two-channel DiST event teacher, official reference vertical and horizontal recordings (5 Hz, 6-mm amplitude) and the square recording with a 6-mm diagonal (5 Hz). A request kept the first prediction when the follow-up had fewer than 30,000 events. Unrequested photographs kept their first prediction. The uniform comparator is the expected policy contrast under equal inclusion probabilities. Both resampling designs rerank the full cohort before restricting to sources with complete blocks. Cohort uncertainty uses 2,000 draws per design. Cross-model differences pair the same photographs, and preserve each model's own request list. [Protocol](PROTOCOL.md) · [Original-condition check](input_checks.json) · [Ordered requests](requested_ids.txt) · [Window inference records](provenance/)

## Replay from released decisions and logits

Run these commands from the repository root with Python 3.11 or later and NumPy. The first replay checks both classifiers, both model-specific request lists and all paired draws. The second also checks every completed prediction and all missing-output flags against the chronological logits.

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python extensions/convnext_continuation/replay.py
unzip -q convnext-continuation-logits.zip -d runs/convnext-chronological
OPENBLAS_NUM_THREADS=1 python extensions/convnext_continuation/replay.py --logits runs/convnext-chronological
```

Each of the four directories includes 36,000 source IDs and a row-aligned float32 array with 1,000 class logits per photograph. Directory names are `first`, `continue`, `horizontal` and `square`. Incomplete follow-ups have a missing logit vector, prediction −1 and blank confidence. The checks reconstruct source matching, chronological event limits, top class, confidence and the first-prediction fallback. [Chronological logits](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.7.0/convnext-continuation-logits.zip) · [All v1.7.0 results](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.7.0)

## Regenerate from official event recordings

Use the original event-camera teacher and pinned author checkout described in the [checkpoint guide](../convnext/README.md). The existing configuration, class mapping, archive and weight hashes are verified before inference. All four modes use original archive order with the same 32-photograph minibatches. For an individual source, `--source-id` preserves its original batch. Reproduction across different software or hardware can introduce numerical differences.

```sh
python -m pip install -r regeneration/requirements.txt
python extensions/convnext_continuation/regenerate.py continue \
  --archive inputs/events/extracted_val_mode_6.zip --weights inputs/convnext_B_dist.tar \
  --upstream inputs/event2rgb-distillation --output runs/convnext-raw/continue
```

Use mode 6 for `first` and `continue`, mode 7 for `horizontal` and mode 3 for `square`. The earlier hash-placed ConvNeXt outputs remain available in [v1.5.0](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.5.0).
