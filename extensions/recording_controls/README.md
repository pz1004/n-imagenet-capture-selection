# Recording controls for a second event-camera scan

This extension compares the next block of a vertical recording with the prefix of a separately recorded 6-mm-diagonal square on the same photographs, and adds a separately recorded vertical alternative. A second comparison starts horizontally and compares vertical with a separate horizontal recording. The camera recorded each trajectory in a separate run. The replay supplies paired recognition outcomes. It has no measurement of motor phase, travel time or settling during a switch.

At 20 ms the separate vertical recording beat the square by 0.75–2.90 cohort accuracy points under directed requests. In a different control, follow-up event counts were matched on each photograph. The square still beat continuation for ConvNeXt-DiST and EventCLIP, while both histogram intervals included zero.

The 36,000 photographs and 900 classes are those used in the earlier block study. These checks were specified before their new outcomes were computed, after results from this cohort had been examined. The [specification](spec/PROTOCOL.md) and local freeze time document that distinction.

| Question | Evidence and code |
|---|---|
| How does the candidate follow-up compare with a separate recording on the same axis? | [Same-axis replay](axis/README.md) and [72 paired contrasts](axis/results/primary_contrasts.csv). Whole-class draws rerank requests in each sample. |
| What happens after matching event counts on each photograph, capping all blocks, or recalibrating batch normalization? | [Count and normalization controls](count/README.md) and [paired estimates and changes from the raw replay](count/results/all_contrasts.csv). |
| What happens with a per-item cutoff, and what label budget is needed? | [Statistical replay](stats/README.md), [absolute accuracies](stats/results/absolute.csv), [cutoff results](stats/results/cutoff.csv) and [label projections](stats/results/label_budget.csv). |
| How do accuracy and elapsed event time compare? | [Measured accuracy and time points](timing_points.json). The 5-, 10- and 20-ms switching delays are hypothetical, applied per switched request. |
| Where are all methods and tables? | [Technical appendix (PDF)](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.12.0/technical-appendix.pdf) and [editable appendix source](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.12.0/technical-appendix-source.zip). |

The held-out photographs were excluded from adaptation and policy fitting. Each eligible classifier uses all 1,000 output classes. A directed request goes to the lowest-confidence 30% of first predictions. The random comparison uses the exact expectation for the same number of requests. An incomplete follow-up consumes a request and retains the first prediction. Cohort accuracy always includes the photographs that received no request.

## Files and verification

The [release](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.12.0) contains a compact CPU result archive, separate score archives by intervention, the technical appendix, a manifest and SHA-256 checksums. Extract the new score archives into one working directory to preserve `axis/` and `count/`. Each score receipt identifies the array files and source order. An unchanged block can reuse its public score from [v1.11.0](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.11.0). Matched-count score files hold five-draw mean probabilities only for changed inputs. Batch-normalization files contain newly estimated running moments and derived scores. The original N-ImageNet archives, the ImageNet photographs and pretrained weights are distributed by their original providers. See the [data guide](../../DATA.md).

After downloading the set of assets to a single directory, verify the downloads there:

```sh
sha256sum --check SHA256SUMS.txt
```

For procedures that run without raw recordings, start with the three module READMEs above. Each specifies any earlier release inputs it uses and shows how to reproduce the result tables. For new forward passes, the axis and count modules describe the required original archives and model files.
