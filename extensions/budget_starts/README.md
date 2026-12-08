# Rotating the starting trajectory

Each of three released classifiers starts from the vertical, horizontal or 6-mm-diagonal square recording of each of the 36,000 test photographs. A 30% request quota buys the next 30,000 events from that recording or the first 30,000 from another recording. A short first observation remains usable, whereas an incomplete follow-up spends the request and retains the initial decision. The frozen protocol, per-photograph decisions, completion counts, full estimates and the starting-trajectory gate are included here. The two additional continuation recordings and short first-block supplements comprise 216,741 new prediction rows with 1,000 logits each; unavailable continuations have missing logits.

## Replay from the per-photograph decisions

Run from the repository root on Linux with Python, NumPy and a C++17 compiler. Each classifier has 10,800 directed requests per starting trajectory. Random requests are evaluated analytically at the same budget. The bootstrap reranks confidence in each resample. The complete-block sensitivity reranks the 34,755 photographs with six complete blocks. A second sensitivity restricts the original request policy to those photographs. For that row, the random expectation matches the realized request fraction within the subset.

```bash
python extensions/budget_starts/replay.py --output /tmp/starting-trajectory-replay --bootstrap
```

Rows of `results/estimates.csv` identify the population, classifier, initial trajectory, follow-up and decision rule. Values are percentage points except absolute accuracies, which are percentages. The paired array order is population (all, complete and reranked, original requests restricted to complete photographs), start (vertical, horizontal, square), rule (replacement, averaging), action (vertical, horizontal, square, with the start's column denoting its continuation), and metric (accuracy, minus continuation, allocation effect, expected random accuracy, expected random minus continuation). Bootstrap files add a leading draw dimension. The six archived draw arrays (two designs for each classifier) are in the [starting-trajectory release asset](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.10.0/starting-trajectory-logits-v1.10.0.zip) at `extensions/budget_starts/results/`. The smaller [results archive](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.10.0/capture-selection-results-v1.10.0.zip) contains identical copies of those arrays. Extract either archive at the repository root to compare a regenerated draw with its archived value. The per-photograph decisions in the repository suffice to regenerate the draws.

## Verify from logits

Extract `starting-trajectory-logits-v1.10.0.zip` from this release into the repository root. The prior vertical continuation and all three prefixes use the v1.8.0 `reference-{first,continue,horizontal,square}-logits` assets for the convolutional classifiers and the v1.9.0 EventCLIP reference logits. Preserve the `extensions/` directories in the ZIPs. For Histogram only the released state (`logits_s0.npy`) is needed from each v1.8.0 asset. Each logit file is indexed by its adjacent prediction CSV.

```bash
python extensions/budget_starts/verify_logits.py
```

## Regenerate the new blocks from the recordings

The original event archives and model weights are distributed by their respective authors. See `data/input_releases.csv`, `extensions/convnext/README.md` and `extensions/strong_reference/REGENERATION.md` for their locations, dependency versions and hashes. The public regeneration command checks the official archive digest and checkpoint identity. It accepts `histogram`, `convnext` or `eventclip`, starting conditions `horizontal` or `square`, and block types `continue` or `short-prefix`. Run from the repository root with CUDA PyTorch. The short-prefix operation returns only the photographs whose recording contains fewer than 30,000 events. The `--source-id` option checks a single photograph using its original batch neighborhood.

```bash
python extensions/budget_starts/regenerate.py histogram horizontal continue \
    --archive /path/to/extracted_val_mode_7.zip --weights /path/to/histogram.tar \
    --output /tmp/hist-horizontal-continuation
python extensions/budget_starts/regenerate.py convnext square short-prefix \
    --archive /path/to/extracted_val_mode_3.zip --weights /path/to/convnext_B_dist.tar \
    --output /tmp/convnext-square-short-prefix
python extensions/budget_starts/regenerate.py eventclip horizontal continue \
    --archive /path/to/extracted_val_mode_7.zip \
    --weights /path/to/ft_text_fsclip_nin_params-vitb16-all_data.pth \
    --clip-weights /path/to/ViT-B-16.pt --openai-clip /path/to/CLIP \
    --eventclip /path/to/EventCLIP --nerv /path/to/NERV \
    --output /tmp/eventclip-horizontal-continuation
```
