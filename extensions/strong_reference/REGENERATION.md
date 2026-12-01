# EventCLIP input and checkpoint verification

This reference replay uses the fine-tuned N-ImageNet EventCLIP ViT-B/16 checkpoint, the learned 1,000-class text vectors, and the upstream event-only classifier. Every action uses that model's own initial confidence. The release contains derived predictions. Obtain the third-party weights and original events from their authors.

## Raw inputs and software

The archived files and SHA-256 digests are listed in `inputs.json`. The four N-ImageNet validation ZIPs are the original-condition archive and modes 6 (vertical), 7 (horizontal), and 3 (6-mm square). Use the 1,000 sorted synsets in `data/class_map.csv` and the frozen sources in `extensions/reference_adaptation/inputs/split_manifest.csv`. Both reside at the root of this study repository under the paths shown. Reproduction of the released GPU scores used PyTorch 2.11.0+cu128 and an NVIDIA RTX 4070 Ti SUPER. Raw regeneration requires PyTorch with CUDA, torchvision, NumPy, Pillow, PyYAML, ftfy, regex, tqdm, and the following source checkouts.

| Source | Version used |
| --- | --- |
| [EventCLIP](https://github.com/Wuziyi616/EventCLIP) | `4d7911e3b05e869589d5a496683ba32ba586c3f7` |
| [OpenAI CLIP](https://github.com/openai/CLIP) | `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6` |
| [NERV](https://github.com/Wuziyi616/nerv) | `1708e4ea638aba54ca31191fbce26191b385f1e0` (v0.3.1) |
| [EventBind, checkpoint diagnostic only](https://github.com/jiazhou-garland/EventBind) | `6a1cc8abd087a9b6ce6ebd4cd844033da61fadfd` |

Download the fine-tuned file `ft_text_fsclip_nin_params-vitb16-all_data.pth` from the authors’ pretrained ZIP (archive SHA-256 `a8f96ce6a375dcd8251887db99a625959b8a94985c30913be7ef44d8f5e036f0`). The base `ViT-B-16.pt` comes from the official OpenAI CLIP model registry. `regenerate.py` verifies both model file digests before loading. Upstream selected the fine-tuned checkpoint using validation accuracy. [EventCLIP checkpoint guide](https://github.com/Wuziyi616/EventCLIP/blob/main/docs/benchmark.md) · [OpenAI CLIP model registry](https://github.com/openai/CLIP/blob/main/clip/clip.py)

## Regenerate logits

From the public repository root, set environment variables to the three checkouts and two weight files. In the commands below, `REGEN` denotes the path to this directory. The reference outputs use 1,000 classes and preserve raw archive ordering.

```sh
python "$REGEN/regenerate.py" --eventclip "$EVENTCLIP_SRC" --openai-clip "$OPENAI_CLIP_SRC" \
  --nerv "$NERV_SRC" --weights "$EVENTCLIP_WEIGHTS" --clip-weights "$CLIP_WEIGHTS" \
  --class-map data/class_map.csv --stage first --archive "$RAW_ZIPS/extracted_val_mode_6.zip" \
  --manifest extensions/reference_adaptation/inputs/split_manifest.csv --output first
```

Use the same mode-6 archive with `--stage continue`, mode 7 with `--stage horizontal`, and mode 3 with `--stage square`. On the original archive, `native` and `original30k` score all 50,000 photographs. To check one supplied per-photograph NPZ, replace `--archive` and `--manifest` with `--source /path/to/recording.npz --source-id synset/ILSVRC2012_val_XXXXXXXX` and supply the source's actual ID. At most 30,000 events enter a chronological model call. Each segment is centered independently before rendering, and incomplete follow-ups receive an all-NaN logit row. The published replay charges that request and retains the first decision.

The native original-condition test selects up to two 70,000-event views according to the upstream convention. Each available view can be shorter. The three original recordings with more than two candidate views use a fixed uniform random draw derived from their source identifiers. The official prediction uses the mean of the per-view softmax probabilities. The archived native logit array contains the upstream mean of per-view logits, whose argmax can differ. The constrained original and four reference stages have one valid view per scored row. The reference confidence and class can both be recovered from their archived logits.

## EventBind calibration diagnostic

The first-choice ViT-L/14 checkpoint was obtained from the authors and its SHA-256 matched the Hugging Face LFS object. With the published configuration, each source conditions its learned text prompts on its event feature. The public forward then extracts the prompts at batch index zero and uses the resulting class text matrix for every source in the batch. This affects an acquisition rule that ranks initial confidence.

The diagnostic uses three reserved calibration photographs and scores the same event embeddings with the 1,000 class prompts from each photograph in turn. Using the first source’s prompts reproduced the upstream two-source computation to within 0.000022 logit units. Changing the source that supplied the prompts changed individual logits by up to 3.13 and changed confidence for each probe. The top class stayed the same on these three photographs. Batch-size-one inference uses each photograph’s own prompts and changes scores relative to the public batched convention. The source-local EventCLIP fallback was specified before scoring either candidate. The stronger EventBind checkpoint supplies no held-out policy estimate in this release. [EventBind checkpoint registry](https://huggingface.co/garlandchou/EventBind/tree/main)

To repeat the diagnostic, install the dependencies for the pinned EventBind checkout (including OpenCV, matplotlib, einops, ftfy and regex) and run the command below. The event branch uses the fixed full class vocabulary. No RGB photograph is used for scoring.

```sh
python "$REGEN/audit_eventbind.py" --eventbind "$EVENTBIND_SRC" --weights "$EVENTBIND_WEIGHTS" \
  --original-archive "$RAW_ZIPS/extracted_val.zip" \
  --manifest extensions/reference_adaptation/inputs/split_manifest.csv --output eventbind_probe.json
```
