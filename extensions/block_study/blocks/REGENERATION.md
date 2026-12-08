# Regenerate block scores from the event recordings

The [four score archives](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/tag/v1.11.0) provide the original inference outputs. Raw regeneration uses the N-ImageNet validation recordings, three released classifiers and the base CLIP weights. The archive and weight hashes are checked before inference. GPU inference used Linux, Python 3.12, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and an RTX 4070 Ti SUPER. Compile the encoders with a C++17 compiler. Install NumPy, Pillow, the PyTorch dependencies, and a matching build of torch-scatter for the authors' DiST parser.

The [ConvNeXt instructions](../../convnext/README.md) identify the teacher's source, checkpoint and git revision. The [EventCLIP instructions](../../strong_reference/REGENERATION.md) identify the EventCLIP, CLIP and NERV checkouts, Python dependencies and both weights. The [input registry](../../../data/input_releases.csv) lists the histogram checkpoint and the recording archives. Place the original validation archives for modes 6 (vertical), 7 (horizontal) and 3 (6-mm square) in a single directory. Mode 7 enters the duration audit.

By default, put the four weights directly under `inputs/` at the repository root, named `histogram.tar`, `convnext_B_dist.tar`, `ft_text_fsclip_nin_params-vitb16-all_data.pth` and `ViT-B-16.pt`. Place the pinned code checkouts under `inputs/event2rgb-distillation`, `inputs/EventCLIP`, `inputs/CLIP` and `inputs/nerv`. To use existing files, set `HISTOGRAM_WEIGHTS`, `CONVNEXT_WEIGHTS`, `EVENTCLIP_WEIGHTS`, `CLIP_WEIGHTS`, `DIST_SRC`, `EVENTCLIP_SRC`, `OPENAI_CLIP_SRC` and `NERV_SRC` to their absolute paths.

Before scoring each new stage, the code compares the class predictions and logits for the original 30,000-event prefixes against archived scores. Extract the [histogram reference](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.6.0/reference-continuation-logits.zip) to `runs/reference-logits/`, the [ConvNeXt reference](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.7.0/convnext-continuation-logits.zip) to `runs/convnext-chronological/`, and the [EventCLIP reference](https://github.com/pz1004/n-imagenet-capture-selection-data/releases/download/v1.9.0/eventclip-reference-logits-v1.9.0.zip) at the repository root. Alternatively, set `HISTOGRAM_REFERENCE`, `CONVNEXT_REFERENCE` and `EVENTCLIP_REFERENCE` to directories containing the respective `first/` and `square/` row tables and logits.

Run these commands from the code repository root. Use an empty scratch directory for newly generated scores. Each completed stage writes a receipt after saving its outputs.

```sh
export NIMAGENET_ARCHIVE_DIR="$PWD/archives"
export BLOCK_STUDY_SCRATCH="$PWD/runs/block-study-regenerated"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd extensions/block_study/blocks
python identities.py
python native_parity.py
python sparse_parity.py
python infer.py
python infer.py --hash
```

The parity checks use the archived event audit and compare input tensors and output probabilities to the authors' loaders. Chronological scoring covers 60,000 events, 11.442 ms and 20 ms. The 30,000-event comparison reuses the archived scores. The hash run fills the missing ConvNeXt continuation and EventCLIP scores needed for the request-list comparison. Incomplete required follow-ups have NaN logits. For EventCLIP rows with two valid views, use the mean of the per-view probabilities in `native_multiview.npz`. Row indices refer to `sources.csv` in the same action directory.
