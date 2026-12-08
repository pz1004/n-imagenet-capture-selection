# Continued acquisition, paired errors and saccade timing

At 30,000 events per block on N-ImageNet, continuing the existing scan recovered 82.03% to 104.10% of the gain over stopping achieved by a square prefix across six classifier–rule pairs. These are point estimates. The public tables include each ratio’s class-clustered interval. Dedicated error tables distinguish label disagreement, correctness disagreement and the cases in which averaging recovers a class that neither block ranked first.

On N-Caltech101, three five-fold training runs use identical source assignments. Their within-run comparisons evaluate onset and matched-phase windows of the second and third commanded saccades against each other and against continuation. Tables report seed-specific paired counts, image- and class-weighted estimates, and category-bootstrap intervals.

Download the [numerical archive](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.15.0/continuation-benchmark-v1.15.0.zip) and [checksums](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.15.0/SHA256SUMS). After extraction, run `python3 verify_release.py` to check every file and reconstruct both datasets’ tables on a CPU. The [technical companion](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.15.0/replay-companion.pdf) gives detailed results and protocol information.

## Browse the numerical results

- [saccade-seeds.csv](saccade-seeds.csv)
- [phase-minus-onset.csv](phase-minus-onset.csv)
- [saccade-error-overlap.csv](saccade-error-overlap.csv)
- [saccade-disagreement-contrasts.csv](saccade-disagreement-contrasts.csv)
- [continuation-recovery.csv](continuation-recovery.csv)
- [recording-error-overlap.csv](recording-error-overlap.csv)
- [recording-disagreement-contrasts.csv](recording-disagreement-contrasts.csv)
