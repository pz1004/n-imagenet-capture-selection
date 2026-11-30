# Reference adaptation and chronological follow-up

After a first vertical scan, each classifier requested exactly one follow-up on its 10,800 least-confident photographs out of 36,000. All alternatives used the same requests within a state. A complete observation supplied the final prediction, and an incomplete observation retained the first prediction. Both counted toward the quota. Five Histogram states per recording condition were fitted with the same 4,500 unlabeled photographs. An additional 4,500 sources from the same 900 classes were reserved for the calibration forecasts.

The 6-mm square minus continuation was -0.06 points (whole-class 95% interval -0.43 to +0.35) for released Histogram, and -0.08 points (whole-class 95% interval -0.38 to +0.24) averaged over five adapted states. The paired change after adaptation was -0.02 points (whole-class 95% interval -0.46 to +0.37). The adapted horizontal-minus-continuation contrast was -0.54 points (whole-class 95% interval -0.85 to -0.21). The released DiST ConvNeXt-Base square-minus-continuation contrast was +0.19 points (whole-class 95% interval -0.16 to +0.54). Each difference uses all 36,000 test photographs as the denominator. The transfer recordings in the earlier study used a different vertical pass, a 3-mm square and a fitted terminal selector.

## Reproduce the numerical results

The CPU replay requires Python 3.11 or later and NumPy 2.x. Run these commands from the repository root or the root of the extracted [results archive](https://github.com/pz1004/n-imagenet-capture-selection/releases/download/v1.8.0/capture-selection-results-v1.8.0.zip).

~~~sh
python -m pip install -r requirements.txt
python extensions/reference_adaptation/replay.py --output rebuilt-reference
python extensions/reference_adaptation/verify_decisions.py
~~~

The replay computes all policy contrasts, calibration forecast errors and 2,000 paired draws under each resampling design. It checks the resulting estimates, intervals, counts and arrays against the release. The request lists are reconstructed from first-scan scores within each draw. The second command verifies every source-level terminal decision and the variability across seeds. Whole-class resampling preserves pairing across calibration and test by sampling the same class indices. The within-class design samples calibration and test photographs separately.

- [Histogram results](results/histogram/RESULTS.md) and [ConvNeXt-Base results](results/convnext/RESULTS.md) give test contrasts, forecast errors, completions, rescues and losses.
- The [standalone accuracy table](results/histogram/standalone_recording_conditions.csv) identifies the window, recording, classifier, population and coverage of each entry. The CPU replay reconstructs it from the source-aligned correctness masks.
- [Inference protocol](PROTOCOL.md), [statistical protocol](STATISTICAL_PROTOCOL.md), [forecast seal](results/histogram/forecast_seal.json), [split](inputs/split_manifest.csv) and [stage receipts](predictions) document the order of the analysis. The test photographs had been used in earlier studies. Forecasts for the new adapted states were sealed before follow-up inference. Published results for the released models were already known.
- Under [predictions](predictions) each CSV contains the source, label, window boundaries, availability, predicted class and maximum softmax probability. Histogram seed 0 denotes the released classifier and seeds 1–5 the paired adaptations. Classes are 0-based indices in the [1,000-class map](../../data/class_map.csv). An incomplete follow-up has class −1 and an empty confidence field. The class decision for an incomplete follow-up falls back to its first block. The ordinal position within each block CSV matches the corresponding logit array. Join different blocks on source ID.

## Scores and raw regeneration

The [v1.8.0 release](https://github.com/pz1004/n-imagenet-capture-selection/releases/tag/v1.8.0) has four optional ZIPs of full float32, 1,000-way scores. Their names identify the first vertical, continuation, horizontal or square window. Extract each ZIP at the repository or results-archive root. Run the following command to verify the SHA-256 digests, class decisions and confidence values against the archived logits. All scores in incomplete rows are NaN.

~~~sh
python extensions/reference_adaptation/verify_logits.py
~~~

To regenerate predictions from sensor data, obtain the corresponding [event archive and Histogram checkpoint](../../data/input_releases.csv) from their providers. For ConvNeXt-Base, obtain the [event teacher checkpoint and its pinned repository](https://github.com/pz1004/n-imagenet-capture-selection/tree/v1.7.0/extensions/convnext). Inference also requires PyTorch, torchvision and, for DiST, a C++ compiler. The study used Python 3.12.3, NumPy 2.5.4, PyTorch 2.11.0+cu128 and an RTX 4070 Ti SUPER. The commands below illustrate evaluation of square seed 1 and the ConvNeXt policy-calibration vertical prefix. Use a fresh destination directory for each run.

~~~sh
python extensions/reference_adaptation/regenerate.py histogram test square --seed 1 --archive "$SQUARE_ZIP" --weights "$HISTOGRAM_TAR" --output regenerated-histogram
python extensions/reference_adaptation/regenerate.py convnext policy first --archive "$VERTICAL_ZIP" --weights "$CONVNEXT_TAR" --upstream "$EVENT2RGB_DIR" --output regenerated-convnext
~~~

The optional argument `--source-id` regenerates one photograph in its original minibatch. The [raw regeneration checks](provenance/raw_regeneration_checks.json) compare example CPU outputs with the archived GPU results. The 15 small [batch-normalization states](states) contain only condition-specific parameters and running moments. They overlay the verified original Histogram checkpoint. To refit one state, the following example uses the [upstream Ev-TTA objective](https://github.com/82magnolia/ev_tta/tree/130fbd35132a25c609f3d32f3e32a1cc426078e2) and a CUDA-enabled PyTorch installation.

~~~sh
python extensions/reference_adaptation/fit_state.py square --seed 1 --archive "$SQUARE_ZIP" --weights "$HISTOGRAM_TAR" --ev-tta "$EVTTA_DIR" --output refitted-square-1
~~~

The refit records its tensor differences from the distributed state. Hardware and library versions can affect floating-point outputs. The [original-condition checks](provenance) use all 50,000 original recordings. The raw event recordings, RGB photographs and upstream model weights are distributed by their respective providers.
