# EventCLIP on the reference trajectories

Starting from the first vertical block, this replication compared another 30,000 vertical events with the first 30,000 events from a separate horizontal or 6-mm-diagonal square recording. The model requested follow-ups for 10,800 of the same 36,000 photographs using only its first-block confidence. All paths and both rules used that list. A completed follow-up either replaced the first class or contributed equal weight to the mean of the two full probability vectors. An incomplete request kept the first class and consumed one request. The first block alone was correct on 14,992 of 36,000 photographs (41.64%).

| Rule | Continuation | Horizontal | 6-mm square | Square minus continuation | Directed minus uniform for square minus continuation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replacement | 44.14% | 43.13% | 44.08% | −0.06 [−0.40, +0.27] | +0.41 [+0.16, +0.66] |
| Probability averaging | 44.57% | 43.88% | 44.66% | +0.09 [−0.23, +0.39] | +0.09 [−0.13, +0.30] |

The first three columns give cohort accuracy. Differences are in percentage points with paired whole-class 95% intervals. Both 2,000-draw bootstrap designs rerank the initial 30% of requests within each draw. Switching from replacement to averaging changed the directed square-minus-continuation contrast by +0.15 points [−0.03, +0.32]. Its allocation advantage declined by 0.33 points (paired change −0.33 [−0.52, −0.13]). This last contrast subtracts the replacement column from the averaging column in each corresponding bootstrap draw. The [full results](results/summary.json) include rescues, losses and third-class recoveries for every action.

## Verification and inputs

The [protocol](PROTOCOL.md) specifies the first-choice EventBind ViT-L/14 model, its fallback and the native accuracy check. The prior ConvNeXt replay it cites has a [published protocol](https://github.com/pz1004/n-imagenet-capture-selection/blob/v1.7.0/extensions/convnext_continuation/PROTOCOL.md). The EventBind implementation coupled first-scan confidence to another photograph in the same batch on reserved calibration examples. [Checkpoint and input verification](REGENERATION.md) describes the paired diagnostic and the independently reproduced EventCLIP results.

EventCLIP native predictions averaged probabilities across valid views and classified 26,590 of the 50,000 original recordings correctly (53.18%, published 53.20%). Argmax of the archived mean logits gives 26,524 correct and differs from the official class on 3,148 recordings. The predictions CSV stores the official class and confidence. Restricting the original recordings to their first 30,000 events gives one view and 22,373 correct (44.746%). All four reference blocks likewise use one view per completed observation. The higher native accuracy does not imply a higher accuracy than the other classifiers at this restricted budget.

## Reproduce the comparison

Run the following from the repository root, or extract the [results archive](https://github.com/pz1004/n-imagenet-capture-selection/releases/download/v1.9.0/capture-selection-results-v1.9.0.zip) and run them from its root. The packaged source-level decisions suffice to verify the two-scan policy counts, changes in correctness, request list and paired intervals.

~~~sh
python -m pip install -r requirements.txt
python extensions/strong_reference/verify.py
~~~

To recompute from the neural network scores, extract the [reference logit archive](https://github.com/pz1004/n-imagenet-capture-selection/releases/download/v1.9.0/eventclip-reference-logits-v1.9.0.zip) at the same root. To check the separate native and original 30,000-event matrices, extract the [original-condition logit archive](https://github.com/pz1004/n-imagenet-capture-selection/releases/download/v1.9.0/eventclip-original-logits-v1.9.0.zip) there as well. Each block directory pairs the logit rows with its own ordered prediction CSV. Run the scorer on a fresh destination.

~~~sh
E=extensions/strong_reference
python "$E/score_blocks.py" "$E/outputs" extensions/reference_adaptation/inputs/split_manifest.csv \
  "$E/requested_ids.txt" rebuilt-eventclip --bootstrap
python "$E/verify.py"
~~~

The [regeneration instructions](REGENERATION.md) describe how to obtain the upstream model and event archives and score each stage directly. The request list records 10,800 unique source IDs. The [first-block receipt](outputs/first/receipt.json) and [request receipt](mask_receipt.json) link the list to the first-stage outputs and its freezing time.
