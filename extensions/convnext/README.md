# Allocating the 6-mm square with ConvNeXt-Base

With 10,800 square scans available for 36,000 photographs, a two-channel DiST ConvNeXt-Base classifier reached **47.24%** top-1 accuracy when requests went to the lowest-confidence vertical predictions. Giving the same square scans to a uniform random subset would yield **45.19%** in expectation. The **2.05-point** difference had 95% intervals of 1.83–2.26 points when resampling photographs within classes and 1.80–2.30 points when resampling whole classes. The square on its own scored 44.31%, compared with 45.57% for vertical. Directed requests corrected 1,514 errors and lost 913 correct decisions. Uniform requests would correct 997.2 and lose 1,133.7 in expectation. [Unrounded results](results/comparison.json)

Both trajectories used 5 Hz motion. The first was a vertical scan of 6-mm amplitude (paper variant 3, release mode 6). Each request replaced the vertical prediction with the prediction from a separate recording of a square with a 6-mm diagonal (variant 5, mode 3). The comparison reused the frozen 900-class test cohort and full 1,000-class output space. Each classifier ranked the 36,000 photographs by its own vertical maximum softmax probability. With this batch rule, the number of requests is fixed and no numerical confidence cutoff is fitted. Each photograph has probability 0.30 of receiving a uniform request, so expected uniform accuracy equals 0.70 times vertical accuracy plus 0.30 times square accuracy. Both bootstrap designs rerank the resampled cohort at the same 30% quota. The independent classifier evaluated the same photographs, recordings and apparatus as the earlier ResNet-34 analyses. [Locally frozen protocol](PROTOCOL.md) · [Source assignments](../../data/source_index.csv)

## Reproduce the result from the released data

From the repository root, run the two commands below with Python 3.11 or later. The replay reconstructs the 10,800 requests and terminal predictions from the classifier outputs in the compressed decision table. It checks the frozen request-list hash, correction and loss counts, all seven estimates and all 4,000 paired bootstrap draws. The optional output directory receives the regenerated request list, summary and draw arrays.

```sh
python -m pip install -r requirements.txt
python extensions/convnext/replay.py --output runs/convnext
```

## Verify the original benchmark and both policy inputs from logits

The separate **convnext-base-logits.zip** asset contains 50,000 original recordings, 45,000 reference vertical recordings and 45,000 variant 5 recordings. Each condition has a row-aligned `predictions.csv` and float32 `logits.npy` of shape (recordings, 1000). Each CSV gives source ID, label, split, event count, crop start (inclusive), stop (exclusive), first and last selected timestamps in microseconds, predicted class and maximum softmax probability. Join different conditions by source ID. Only the 36,000 test photographs enter the policy evaluation. The 9,000 calibration photographs accompany the two shifted conditions. The 5,000 original recordings labeled `pilot_excluded` belong to the Mini classes. [Logits and predictions](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.5.0/convnext-base-logits.zip)

```sh
curl -fL -o convnext-base-logits.zip https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.5.0/convnext-base-logits.zip
echo "493f2acea04c44025fd21125d985e988d45fc7ffe8777ad3e1b3e74e22b1a173  convnext-base-logits.zip" | sha256sum -c -
mkdir -p runs/convnext-logits
unzip -q convnext-base-logits.zip -d runs/convnext-logits
python extensions/convnext/replay.py --logits runs/convnext-logits --output runs/convnext-from-logits
```

The original, training-matched 3-mm square gave 26,163 correct predictions out of 50,000 (52.326%). Yasuki et al. reported 52.42% using their original procedure. The published teacher samples a contiguous crop of 30,000 events. For this comparison, the photograph ID fixed a common relative crop position across physical scans, using the full recording when fewer events were available. On three calibration photographs under each trajectory, the input tensors and CPU logits matched the authors' parser and model, and all nine GPU argmaxes agreed. The local protocol freeze preceded evaluation of the independent model. The first-scan request mask was recorded before the first square production batch finished. [Published Table 10](https://arxiv.org/html/2609.30478v1#A1.T10) · [Original check](original_gate.json) · [Model, inputs and calibration checks](provenance.json) · [Request-mask receipt](request_mask_receipt.json)

## Regenerate the predictions from physical recordings

The raw inference script reads the authors' checkpoint, checks its hash and loads all 344 tensors into a two-channel torchvision ConvNeXt-Base. It checks the configuration and class indices against the pinned author release and requires the raw archive, source index and class mapping to match their recorded digests. The C++17 DiST encoder applies the teacher's neighborhood denominator guard. The recorded environment used Ubuntu Linux, Python 3.12.3, NumPy 2.5.4, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and an RTX 4070 Ti SUPER. Floating-point differences can occur across hardware and library versions. [Teacher code and checkpoint](https://github.com/snskysk/event2rgb-distillation/tree/4e18791efe2a547d9b1c2fab8e272df0777f491e) · [Official event archives](https://huggingface.co/datasets/82magnolia/N-ImageNet) · [Recorded conditions](provenance.json)

For Linux, install a C++17 compiler and the PyTorch/torchvision builds for the selected device. The study versions are pinned in `regeneration/requirements.txt`. Place the three official ZIPs in `inputs/events/` with their upstream names, `extracted_val.zip`, `extracted_val_mode_6.zip` and `extracted_val_mode_3.zip`. Acquire the **event-input ConvNeXt-Base teacher** from the authors, then run from the repository root.

```sh
python -m pip install -r regeneration/requirements.txt gdown
mkdir -p inputs
git clone https://github.com/snskysk/event2rgb-distillation.git inputs/event2rgb-distillation
git -C inputs/event2rgb-distillation checkout --detach 4e18791efe2a547d9b1c2fab8e272df0777f491e
gdown --no-cookies 1KbpnhpOgl6priG6DIb1ILZYEEsdEOXZv -O inputs/convnext_B_dist.tar
for condition in original vertical variant5; do
  python extensions/convnext/regenerate.py "$condition" --archives inputs/events \
    --weights inputs/convnext_B_dist.tar --upstream inputs/event2rgb-distillation \
    --output "runs/convnext-raw/$condition" || exit 1
done
python extensions/convnext/replay.py --regenerated runs/convnext-raw --output runs/convnext-raw-replay
```

The original run checks the prespecified one-percentage-point tolerance before the loop proceeds to the shifted conditions. Use a new output directory for each inference run. The replay prints the results from newly generated scores and applies the same 50,000-image benchmark screen.

### Released measurements

| File | Contents |
|---|---|
| [Per-source decisions](results/decisions.csv.gz) | The 36,000 test source IDs and labels, first-scan confidence, both predicted classes, request indicator and terminal prediction. |
| [Accuracy and counts](results/comparison.json) | Standalone, policy and paired estimates, 95% percentile limits, corrections, losses and the original-condition check. |
| [Within-class draws](results/bootstrap_within.npy) and [whole-class draws](results/bootstrap_whole_class.npy) | Each array has 2,000 rows and seven columns ordered by `bootstrap_columns` in the results JSON. |
| [Independent verification](results/independent_verification.json) | Counts of verified source logits and crops, and an independent reconstruction of all seven statistics in every bootstrap draw. |
| [Raw input checks](raw_input_audit.json) | Full recording archive hashes, the three-way source match and verification of the teacher's 1,000 output classes. |
