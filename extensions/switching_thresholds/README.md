# Switching thresholds and the equal acquisition deadline

## Switching overhead

For each budget and classifier, all candidate follow-ups use the same photographs selected by first-block confidence. The timing map compares a separately recorded 6-mm square or alternate vertical setting with the next block from the original vertical recording. It covers three released classifiers and three five-fold supervised ResNet-34 fits, two fusion rules, and five choices of block budget or placement. At a value of one second per additional correct decision, the estimated overhead is the recognition gain per request, expressed in seconds, minus the extra collection time. These thresholds are upper bounds against the best available continuation because a continuing drive can also collect evidence while another drive is switching.

From vertical onset at 30,000 events per block, the alternate vertical setting allowed an estimated 59–60 ms for the released ResNet-34 and 43 ms for the released ConvNeXt. For the three supervised ResNet-34 fits the estimates were 8–17 ms. Each fit supplied its own requests. The [120 thresholds](decision_map.csv) include raw returns, time differences and 95% simultaneous intervals across the map.

## Equal acquisition deadline

Three released classifiers each requested 10,800 follow-ups among 36,000 photographs. A 10-ms switch was assumed after the initial 10 ms of vertical acquisition. On this branch the first 10 ms of a separate square recording occupies the final 10 ms of the common 30-ms acquisition deadline. On the continuing branch vertical events can fill both subsequent windows. The recorded clock excludes inference time. Under replacement and probability averaging, five of six point estimates favored extended continuation over the square. The simultaneous intervals favored extended continuation for ConvNeXt with averaging and for EventCLIP under both rules. Each of the other three intervals included zero.

[Paired accuracy contrasts, counts and simultaneous intervals](deadline_contrasts.csv) · [Recording coverage by deadline](vertical_duration_coverage.csv)

## Reproduce the analyses

Download the [numerical archive](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.17.0/balanced-timing-replay.zip) and [checksum](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.17.0/SHA256SUMS) to the same directory. On a system with Python 3.11 or newer, NumPy, SciPy, pandas and Matplotlib, the following commands verify and replay the download.

```sh
sha256sum -c SHA256SUMS
python -m zipfile -e balanced-timing-replay.zip balanced-timing-replay
python -B balanced-timing-replay/replay.py
```

The replay uses the CPU and needs about 1 GB of temporary space. It verifies 125 file digests, then reconstructs the thresholds and 240,000 resampled values and the deadline estimates and 24,000 paired contrasts. It also checks horizontal controls, completion, class-difficulty and selector diagnostics, placement estimates, and illustrative actuator scales. The inputs include source identifiers, labels, first-window confidence scores, predictions, fold assignments and observed timing summaries. Follow-up decisions cover the requests contributing to the reported estimates and the archived class resamples. A new request policy can require fresh inference.

These are exploratory replays of recorded streams. The intervals condition on the available recordings and fitted classifiers. The [preceding release](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.16.0) contains the original fixed-offset and ResNet-34 averaging deadline analyses. The [input guide](../../DATA.md) identifies upstream data and checkpoint providers.
