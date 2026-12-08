"""Regenerate EventCLIP logits for one recording or a full reference archive."""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

FIELDS = ['source_id', 'label', 'raw_events', 'start', 'stop', 'first_us',
          'last_us', 'evaluated', 'prediction', 'msp']
STAGES = ('native', 'original30k', 'first', 'continue', 'horizontal', 'square')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(4 * 2**20), b''):
            h.update(data)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_model(args, labels):
    """Import the authors' inference modules without the unrelated Lightning trainer."""
    sys.path[:0] = [str(args.openai_clip), str(args.eventclip)]
    pkg = ModuleType('nerv')
    pkg.__path__ = []
    sys.modules['nerv'] = pkg
    training = ModuleType('nerv.training')
    sys.modules['nerv.training'] = training
    folder = args.nerv / 'nerv/training'
    training.BaseParams = load_module('nerv.training.params', folder/'params.py').BaseParams
    training.BaseModel = load_module('nerv.training.model', folder/'model.py').BaseModel
    pkg.utils = load_module('nerv.utils', args.nerv/'nerv/utils/io.py')
    import clip
    from models import build_model
    from datasets.utils import center_events
    from datasets.vis import events2frames

    assert digest(args.clip_weights) == '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
    assert digest(args.weights) == 'e6cf3567c299703cf59cea39163b0ef9d1018300eec718cd92d57fc1aa393ebb'
    base, transform = clip.load(str(args.clip_weights), device='cuda', jit=False)
    config_file = args.eventclip/'configs/ftclip/ft_text_fsclip_nin_params-vitb16.py'
    params = load_module('nimagenet_parameters', config_file).EventCLIPParams()
    vocab = args.eventclip/'datasets/files/CLIP-IN_ClassNames.txt'
    classes = dict(line.split(' ', 1) for line in vocab.read_text().splitlines()[:1000])
    assert sorted(classes) == labels and len(labels) == 1000
    params.clip_dict = dict(params.clip_dict, clip_model=base,
                            class_names=[classes[key] for key in labels])
    params.adapter_dict = dict(params.adapter_dict, in_dim=base.visual.output_dim)
    model = build_model(params)
    model.load_weight(str(args.weights), strict=True)
    return model.cuda().eval(), transform, center_events, events2frames


def windows(data, stage, source_id, transform, center_events, events2frames):
    total = len(data)
    start = min(total, 30000) if stage == 'continue' else 0
    stop = total if stage == 'native' else min(total, start + 30000)
    block = data[start:stop]
    available = stage in ('native', 'original30k', 'first') or len(block) == 30000
    timing = [total, start, stop, int(block['t'][0]) if len(block) else -1,
              int(block['t'][-1]) if len(block) else -1, int(available)]
    if not available:
        return timing, []
    events = np.stack([block['x'], block['y'], block['t'].astype(float) / 1e6,
                       np.where(block['p'], 1, -1)], axis=1).astype(np.float32)
    events = center_events(events, (480, 640))
    images = events2frames(events, shape=(480, 640), N=70000,
                          split_method='event_count', convert_method='event_histogram',
                          grayscale=True, count_non_zero=False, background_mask=True)
    if len(images) > 2:
        seed = hashlib.sha256(('eventclip-native/' + source_id).encode()).digest()[:8]
        rng = np.random.default_rng(int.from_bytes(seed, 'big'))
        images = images[rng.choice(len(images), 2, replace=False)]
    return timing, [transform(Image.fromarray(image)) for image in images]


def predict_batch(items, stage, model, transform, center_events, events2frames):
    allowed_views = 2 if stage == 'native' else 1
    inputs = torch.zeros((len(items), allowed_views, 3, 224, 224))
    masks = torch.zeros((len(items), allowed_views), dtype=torch.bool)
    records = []
    for index, (source_id, label, stream) in enumerate(items):
        with np.load(stream, allow_pickle=False) as recording:
            data = recording['event_data'].reshape(-1)
        timing, views = windows(data, stage, source_id, transform, center_events, events2frames)
        records.append([source_id, label, *timing, -1, ''])
        if views:
            inputs[index, :len(views)] = torch.stack(views)
            masks[index, :len(views)] = True
    completed = masks.any(1)
    logits = np.full((len(items), 1000), np.nan, np.float32)
    if completed.any():
        result = model({'img': inputs[completed].cuda(), 'valid_mask': masks[completed].cuda()})
        values = result['logits'].float().cpu().numpy()
        if stage == 'native':
            probabilities = result['probs'].float().cpu().numpy()
            predictions = probabilities.argmax(1)
            confidence = probabilities.max(1)
        else:
            predictions = values.argmax(1)
            centered = values.astype(float) - values.max(1, keepdims=True)
            confidence = 1.0 / np.exp(centered).sum(1)
        logits[completed.numpy()] = values
        for index, pred, score in zip(completed.nonzero().flatten(), predictions, confidence):
            records[index][-2:] = [int(pred), float(score)]
    return records, logits


def read_labels(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row['label']) for row in rows] == list(range(1000))
    return [row['synset'] for row in rows]


def source_key(member):
    p = Path(member)
    return p.parent.name + '/' + p.stem


def run(args):
    torch.set_num_threads(1)
    labels = read_labels(args.class_map)
    lookup = {key: idx for idx, key in enumerate(labels)}
    model = load_model(args, labels)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.source:
        source_id = args.source_id or source_key(args.source)
        label = lookup[source_id.split('/')[0]]
        rows, scores = predict_batch([(source_id, label, args.source)], args.stage, *model)
        np.save(args.output/'logits.npy', scores)
        with (args.output/'predictions.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows(rows)
        return
    if args.stage not in ('native','original30k') and args.manifest is None:
        raise ValueError('The reference stages require --manifest.')
    test = set()
    if args.manifest:
        with args.manifest.open(newline='') as stream:
            test = {r['source_id'] for r in csv.DictReader(stream) if r['split'] == 'test'}
        assert len(test) == 36000
    registry = json.loads((Path(__file__).parent/'inputs.json').read_text())
    assert digest(args.archive) == registry['stage_archives'][args.stage]['sha256']
    with args.archive.open('rb', buffering=8*2**20) as fp, ZipFile(fp) as archive:
        entries = [(source_key(i.filename), i) for i in archive.infolist() if i.filename.endswith('.npz')]
        assert len(entries) == len(set(key for key, _ in entries)) == 50000
        if args.stage not in ('native', 'original30k'):
            entries = [(key, i) for key, i in entries if key in test]
            assert len(entries) == 36000
        out = np.lib.format.open_memmap(args.output/'logits.npy', mode='w+',
                                        dtype=np.float32, shape=(len(entries), 1000))
        with (args.output/'predictions.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            for lo in range(0, len(entries), 40):
                group = entries[lo:lo+40]
                batch = [(key, lookup[key.split('/')[0]], io.BytesIO(archive.read(member)))
                         for key, member in group]
                rows, values = predict_batch(batch, args.stage, *model)
                out[lo:lo+len(batch)] = values
                writer.writerows(rows)
        out.flush()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('eventclip', 'openai-clip', 'nerv', 'weights', 'clip-weights', 'class-map', 'output'):
        p.add_argument('--'+name, required=True, type=Path)
    p.add_argument('--stage', required=True, choices=STAGES)
    input_mode = p.add_mutually_exclusive_group(required=True)
    input_mode.add_argument('--source', type=Path)
    input_mode.add_argument('--archive', type=Path)
    p.add_argument('--source-id')
    p.add_argument('--manifest', type=Path)
    with torch.inference_mode():
        run(p.parse_args())
