# Second observations and continued acquisition

The [v1.13.0 release](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.13.0) provides the complete CPU replay for the N-ImageNet and N-Caltech101 comparisons. Download [paired-replay-v1.13.0.zip](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.13.0/paired-replay-v1.13.0.zip) and the accompanying [SHA256SUMS](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.13.0/SHA256SUMS) into the same directory.

```sh
sha256sum -c SHA256SUMS
unzip -q paired-replay-v1.13.0.zip -d paired-replay-v1.13.0
cd paired-replay-v1.13.0
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.4.6 pandas==3.0.3 scipy==1.17.1 matplotlib==3.11.0
python verify_replay.py
```

The [precision table](precision.csv) and [paired results](paired-results.json) can be inspected directly on GitHub. From a source checkout, `python extensions/paired_replay/precision.py --root /path/to/extraction --output precision-rebuilt.csv` and `python extensions/paired_replay/paired_check.py /path/to/extraction` run those checks against the extracted archive. The reference environment used Python 3.12. The verifier checks the file digests, rebuilds the numerical results in a temporary directory and compares them with the archive. No GPU or raw image download is needed for this replay.

| Location inside the archive | Contents |
|---|---|
| `paired-replay/fit-orientation` | Follow-up accuracies on requested photographs, the change under probability averaging, source-image gradient measurements and paired whole-class intervals |
| `paired-replay/evidence` | First-block logits, confidence rankings, request masks, paired draws and sensitivity to the score used to request another observation |
| `paired-replay/ncaltech` | Frozen data partitions and protocol, a trained classifier, logits, per-photograph predictions and event counts for eight windows in N-Caltech101 |
| `validation/precision` | Comparison of projected calibration precision with observed interval widths on 10,800 labeled test requests per classifier |
| `validation/paired` | Reproduction of the averaging contrasts, the gradient subgroup results and the event-count comparison on the 523 N-Caltech101 requests |

The N-ImageNet inputs are predictions, measurements and source identifiers derived from physical recordings of ImageNet photographs. The original [N-ImageNet recordings](https://82magnolia.github.io/n_imagenet/), [ImageNet photographs](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php) and [N-Caltech101 recordings](https://doi.org/10.17632/cy6cvx3ryv.1) are distributed by their respective providers. The supplied N-Caltech101 checkpoint was trained from scratch on the archived training split.
