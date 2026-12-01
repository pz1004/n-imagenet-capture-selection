"""Check whether EventBind assigns a batch-independent confidence to each photograph."""
import argparse
import copy
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import yaml


def main(args):
    sys.path[:0] = [str(args.eventbind/'model'), str(args.eventbind)]
    from clip.model import build_model
    from model.EventCLIP import EventCLIP
    from Dataloader.Imagenet.dataset import Nimagenet1k

    digest = hashlib.sha256()
    with args.weights.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 2**20), b''):
            digest.update(chunk)
    assert digest.hexdigest() == '38663c1a3065ea5b14fefa19bfa79265071685caa743c10859f5c7e7aeba9320'
    torch.set_num_threads(2)
    state = torch.load(args.weights, map_location='cpu', weights_only=True, mmap=True)
    prefix = 'module.prompt_init.clip_model.'
    raw = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    base = build_model(raw)
    config = yaml.safe_load((args.eventbind/'Configs/N-Imagenet.yaml').read_text())
    folder = args.eventbind/'Dataloader/Imagenet'
    synset_to_index = json.loads((folder/'NImagenet_foldername_idx.json').read_text())
    synset_to_name = json.loads((folder/'Imagenet-1k_classnames.json').read_text())
    synsets = sorted(synset_to_index, key=synset_to_index.get)
    assert [synset_to_index[key] for key in synsets] == list(range(1000))
    config['Dataset']['Classnames'] = str(folder/'NImagenet_foldername_idx.json')
    config['Dataset']['Imagenet_dict_path'] = ''
    net = EventCLIP(config, base, copy.deepcopy(base))
    # Resolve the authors' split-specific class indices independently of filesystem listing order.
    names = [synset_to_name[key] for key in synsets]
    net.prompt_init.classnames_list = names
    net.prompt_leranable.classnames_list = names
    net.load_state_dict({key.removeprefix('module.'): value for key, value in state.items()}, strict=True)
    net = net.eval().float().cuda()

    with args.manifest.open(newline='') as stream:
        calibration = sorted(r['source_id'] for r in csv.DictReader(stream) if r['split'] == 'calibration')
    sources = [calibration[i] for i in [72, 5478, 8562]]
    loader = Nimagenet1k.__new__(Nimagenet1k)
    frames = []
    with ZipFile(args.original_archive) as archive:
        entries = {Path(name).parent.name + '/' + Path(name).stem: name
                   for name in archive.namelist() if name.endswith('.npz')}
        for key in sources:
            with np.load(io.BytesIO(archive.read(entries[key])), allow_pickle=False) as data:
                record = data['event_data'].reshape(-1)
            ev = np.stack([record['x'], record['y'], record['t'].astype(float) / 1e6,
                           record['p'].astype(np.uint8)], axis=1)
            count = len(ev) // 40000
            ev, padded = loader.pad_event_stream(ev, 200000)
            views = []
            for i in range(5):
                if padded and i > count:
                    frame = np.full((224, 224, 3), 255.)
                else:
                    view = ev[i*40000:(i+1)*40000]
                    frame = loader.generate_event_image_EventBind(view, (224, 224), 'rgb')
                views.append(frame)
            frames.append(np.stack(views).transpose(3, 0, 1, 2))
    events = torch.tensor(np.stack(frames), device='cuda', dtype=torch.float32)
    features, _ = net.event_encoder(events, [5] * len(events))
    features = torch.nn.functional.normalize(features, dim=-1)
    vocabulary = np.arange(1000)
    scores = []
    for i in range(len(sources)):
        text = net.genenrate_text_prompt(features[i:i+1], vocabulary, True)
        scores.append((100 * features @ text.T).cpu().numpy())
    both = net.genenrate_text_prompt(features[:2], vocabulary, True)
    batch_scores = (100 * features[:2] @ both.T).cpu().numpy()
    np.testing.assert_allclose(batch_scores, scores[0][:2], atol=2e-3, rtol=1e-5)
    result = {'sources': sources, 'class_count': len(synsets),
              'whole_batch_matches_first_prompt_max_abs': float(np.abs(batch_scores-scores[0][:2]).max()),
              'rows': []}
    for key, array in zip(sources, scores):
        msp = 1.0 / np.exp(array - array.max(1, keepdims=True)).sum(1)
        result['rows'].append({'prompt_source': key,
                               'max_abs_vs_first_prompt': np.abs(array-scores[0]).max(1).tolist(),
                               'top1': array.argmax(1).tolist(), 'msp': msp.tolist()})
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('eventbind','weights','manifest','original-archive','output'):
        parser.add_argument('--'+field, type=Path, required=True)
    with torch.inference_mode():
        main(parser.parse_args())
