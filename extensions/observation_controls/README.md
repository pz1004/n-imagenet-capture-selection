# Paired observation, saccade phase and class sampling

This archive extends the [v1.13.0 paired replay](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.13.0) with five-fold N-Caltech101 predictions, N-ImageNet event-rate controls, and a comparison of precision under two class-sampling designs. The included data support CPU replay of the estimates. Training from the original event recordings requires separate downloads and a CUDA installation.

Download the [numerical archive](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.14.0/observation-controls-v1.14.0.zip) and the [checksums](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.14.0/SHA256SUMS). After extracting the ZIP, run `python3 verify_release.py` from its root. The verifier checks every file digest and reproduces the three numerical analyses in a temporary directory. Python 3.12, NumPy, pandas and SciPy support the numerical checks. Matplotlib is needed to render the optional figure.

- **N-Caltech101.** Every one of the 8,709 recordings has out-of-fold predictions for 12 command-relative windows from its assigned classifier. Within each held-out fold the 30% least-confident first predictions receive each alternative, for 2,614 requests in total at each duration. Results include replacement and averaging, event counts, class-balanced effects, class-specific counts, and source-gradient subgroups. The directory includes runnable code, all five sets of logits, checkpoints, fold memberships and training records. See the N-Caltech101 README in the extracted ZIP.
- **N-ImageNet activity and recognition.** Among 45,000 paired photographs, the source-image gradient index correlated positively with the horizontal-to-vertical event-rate ratio. At the reference 30,000-event budget, relative recognition gains generally ran in the opposite direction from the event-rate prediction both with all photographs and with confidence-selected requests. See the activity README in the extracted ZIP.
- **Precision and paired comparisons.** Separate projections cover fixed classes and a changing class mix. The replay reconstructs within-class and whole-class intervals from signed decisions and verifies the 100% request, fusion, and transfer comparisons. See the precision README in the extracted ZIP.
- **Detailed comparison tables.** Counts, standalone follow-up accuracy on completed requests, joint error summaries and paired changes under replacement and averaging are in the [six tables](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.14.0/follow-up-tables.pdf). The TeX source is alongside the PDF.
- **Comparison figure.** The plot and its two input tables are in `figure/`. From that directory run `python3 figure.py`. To use a local licensed installation of Arial, set `REPLAY_FONT_DIR` to the directory containing its TrueType files. The script otherwise uses an available sans-serif font.

Original images, event recordings and pretrained N-ImageNet weights can be obtained from the upstream projects. The derived files here represent offline observations. Every candidate is compared on the same requested photographs within a classifier, starting block and budget.

## Numerical results

- [Saccade comparisons](ncaltech-results.csv)
- [N-Caltech101 gradient subgroups](ncaltech-gradient-recognition.csv)
- [N-ImageNet event-rate control](nimagenet-activity.csv)
- [N-ImageNet recognition control](nimagenet-recognition.csv)
- [Class sampling and paired estimates](precision-and-comparisons.json)
