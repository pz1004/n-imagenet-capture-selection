# Allocating square scans at fixed request budgets

Each point on the curves asks which photographs should receive a square scan when exactly that many requests are available. The first scan is reference vertical and the follow-up is the 6-mm-diagonal square (variant 5). Each uses a source-hashed window of up to 30,000 events. A request accepts the square's top class. The target is the signed change in correctness across all 36,000 evaluation photographs.

At a 30% budget (10,800 requests), low vertical maximum softmax probability (MSP) gave 38.70% accuracy for Event Histogram ResNet-34 and 47.24% for DiST ConvNeXt-Base. Prioritizing high entropy instead cost 0.50 points for Histogram (whole-class 95% interval −0.68 to −0.33) and 0.23 for ConvNeXt (−0.39 to −0.05). Prioritizing the Histogram regression's predicted gain added 0.14 points over MSP (−0.09 to +0.36). Both the regression and its penalty were fitted on 9,000 calibration photographs. The margin rule and comparisons at other budgets are descriptive. The reported uncertainty is pointwise at 30%. [Estimates, counts and paired intervals](results/comparison.json) · [All 1,111 budget points](results/budget_curves.csv) · [Frozen protocol](PROTOCOL.md)

## Replay the curves and comparisons

From the repository root, use Python 3.11 or later. The first program refits the Histogram regression, reconstructs both published MSP request masks and verifies all curve points and bootstrap draws. The second checks counts and budget endpoints via an independent calculation. It checks every draw and directly refits the row-level standardized regression on the original calibration set and 102 bootstrap samples.

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python extensions/square_budgets/replay.py
OPENBLAS_NUM_THREADS=1 python extensions/square_budgets/verify.py
```

The compressed rows give source ID, label, both predictions, signed gain, first-scan duration (ms), MSP, predictive entropy (nats), top-two probability margin and, for Histogram, the regression score. Each draw array lists three contrasts in the column order of `comparison.json`. Each associated fit array gives the selected penalty followed by the five coefficients in the order specified in `calibration_fit.json`. Both designs refit the regression and rerank at the exact quota on every draw. The uniform curve is the expected accuracy under equal inclusion probabilities. The label-informed ceiling spends requests on corrections first, then unchanged correctness, then losses. Both meet square-alone accuracy at 100%. [Model coefficients](results/calibration_fit.json) · [Independent verification record](results/verification.json)

To render the two-panel budget comparison from its source table, use the plotting command below. Supply `--font-dir` if Arial is installed outside the usual font search path. Change the output suffix to `.png` for a raster figure.

```sh
python -m pip install 'matplotlib>=3.7'
python extensions/square_budgets/plot.py runs/square-budgets.pdf
```

## Check scores against all 1,000 logits

The Histogram archive contains calibration and test splits for the vertical and variant 5 scans. The earlier ConvNeXt release contains both splits in each scan directory. The optional checks align rows by source ID and verify scores, labels, durations and per-path top classes. Only the frozen 36,000 test photographs enter a budget curve. [Histogram logits](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.6.0/histogram-square-budget-logits.zip) · [ConvNeXt logits](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.5.0/convnext-base-logits.zip)

```sh
python -m pip install scipy
unzip -q histogram-square-budget-logits.zip -d runs/histogram-budgets
unzip -q convnext-base-logits.zip -d runs/convnext-logits
OPENBLAS_NUM_THREADS=1 python extensions/square_budgets/replay.py \
  --histogram-logits runs/histogram-budgets --convnext-logits runs/convnext-logits
```

For Histogram inference from the official archives, install `regeneration/requirements.txt` and run the following from the repository root. The vertical and square ZIPs are release modes 6 and 3, respectively. Use new output directories. The ConvNeXt extension gives the event-teacher checkpoint, DiST code revision and raw-regeneration commands. [Official input versions](../../data/input_releases.csv) · [ConvNeXt regeneration](../convnext/README.md)

```sh
for split in calibration test; do
  python extensions/reference_continuation/regenerate.py hash_vertical --split "$split" \
    --archive inputs/events/extracted_val_mode_6.zip --weights inputs/histogram.tar \
    --output "runs/histogram-raw/$split/vertical" || exit 1
  python extensions/reference_continuation/regenerate.py hash_square --split "$split" \
    --archive inputs/events/extracted_val_mode_3.zip --weights inputs/histogram.tar \
    --output "runs/histogram-raw/$split/variant5" || exit 1
done
```
