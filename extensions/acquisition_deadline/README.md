# Block placement and acquisition deadlines

These analyses compare two follow-up observations on the same photographs selected by first-block confidence. Vertical continuation takes the next block of the original stream. The square alternative takes a block from a separate 6-mm square recording. N-ImageNet contains no confidence-triggered change of motion.

## Fixed offset

The common cohort contains 35,616 photographs with an eligible first vertical block at both starts. Each classifier requests 10,685 photographs at each placement. The request list is recalculated after skipping the first 30,000 events. At one second per additional correct decision, the largest estimated affordable delay over continuation was 8 ms at onset (simultaneous 95% interval −7 to 23 ms) and 16 ms after the offset (2 to 31 ms), both for CNX-DiST with probability averaging. All twelve paired intervals for the change with placement included zero. The full 36,000-photograph onset estimates are given separately.

[Placement estimates and simultaneous intervals](fixed-offset.csv) · [Paired differences between placements](fixed-offset-changes.csv)

## Equal acquisition deadline

R34-Hist requested 10,800 follow-ups after the first 10 ms of vertical acquisition on 36,000 photographs. The replay assigned 10 ms to the assumed switch and 10 ms to the square observation. Vertical acquisition could continue through both intervals. The analysis averaged the available window predictions and excluded inference time. The square gained 0.45 percentage points over one continuation (95% interval 0.12 to 0.83). At the common 30-ms acquisition deadline the square reached 40.15% accuracy and extended continuation reached 40.54%, a difference of −0.39 points (−0.74 to −0.02).

[Decision counts, accuracies, coverage and paired intervals](equal-deadline.json)

## Reproduce the results

The [v1.16.0 release](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.16.0) distributes the derived inputs, scripts and numerical checks. Each download has its own instructions. Verify the downloads against [SHA256SUMS](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.16.0/SHA256SUMS).

| Download | Contents |
| --- | --- |
| [Continued-acquisition replay](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.16.0/continued-acquisition-replay.zip) | Fixed-offset and equal-deadline inputs and analyses, timing and routing comparisons, training controls, and simulation diagnostics. |
| [Paired budget and saccade replay](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.16.0/paired-budget-and-saccade-replay.zip) | N-ImageNet event and time budgets, plus N-Caltech101 held-out predictions, fold assignments and count controls. |
| [Time-budget controls](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.16.0/time-budget-controls.zip) | Window duration, request-list changes, input density and count-matched comparisons on scheduled saccades. |
| [Native-resolution N-Caltech101 checkpoints](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.16.0/native-ncaltech101-checkpoints.zip) | Fifteen full-width ResNet-18 fold models across three training seeds. The numerical replays run without these optional weights. |

The [original replay](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.15.0) and [technical companion](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.15.0/replay-companion.pdf) document the earlier analyses. Raw photographs, event recordings and upstream pretrained classifiers are distributed by their respective providers. [Input sources](../../DATA.md)
