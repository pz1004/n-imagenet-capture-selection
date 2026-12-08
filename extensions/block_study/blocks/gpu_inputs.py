"""Verified GPU models and event encoders for the block replay."""
import ctypes
import json
import os
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from config import HERE, ROOT, csvrows

sys.path.insert(0, str(ROOT))
from regeneration.infer import channel_indices, classifier
from extensions.convnext.regenerate import load_model as convnext_model
from extensions.dist.regenerate import build_encoder
from extensions.strong_reference import regenerate as clip_replay

def local_path(variable, fallback):
    return Path(os.environ.get(variable, ROOT / fallback)).expanduser().resolve()

def split_manifest():
    return ROOT / 'extensions/reference_adaptation/inputs/split_manifest.csv'

def reference_dirs():
    return [
        local_path('HISTOGRAM_REFERENCE', 'runs/reference-logits'),
        local_path('CONVNEXT_REFERENCE', 'runs/convnext-chronological'),
        local_path('EVENTCLIP_REFERENCE', 'extensions/strong_reference/outputs'),
    ]

WEIGHTS = {
    'histogram': ('HISTOGRAM_WEIGHTS', 'histogram.tar'),
    'convnext': ('CONVNEXT_WEIGHTS', 'convnext_B_dist.tar'),
    'eventclip': ('EVENTCLIP_WEIGHTS', 'ft_text_fsclip_nin_params-vitb16-all_data.pth'),
    'clip': ('CLIP_WEIGHTS', 'ViT-B-16.pt'),
}

def checkpoint(model):
    var, filename = WEIGHTS[model]
    return local_path(var, Path('inputs') / filename)

def teacher_source():
    path = local_path('DIST_SRC', 'inputs/event2rgb-distillation')
    sys.path[:0] = [str(path), str(path / 'train_event_teacher')]
    return path

@lru_cache(maxsize=1)
def teacher_encoder():
    teacher_source()
    from train_event_teacher.data.imagenet import reshape_then_acc_adj_sort
    return reshape_then_acc_adj_sort

@lru_cache(maxsize=1)
def compiler_dir():
    return tempfile.TemporaryDirectory(prefix='nimagenet-encoders-')

@lru_cache(maxsize=1)
def dist_library():
    return build_encoder(Path(compiler_dir().name), ROOT / 'extensions/convnext/encode.cpp')

@lru_cache(maxsize=1)
def raster_library():
    library = Path(compiler_dir().name) / 'raster.so'
    subprocess.run(['g++', '-std=c++17', '-O3', '-fPIC', '-shared', str(HERE / 'raster.cc'),
                    '-o', str(library)], check=True)
    lib = ctypes.CDLL(str(library))
    def buffer(dtype):
        return np.ctypeslib.ndpointer(dtype, flags='C_CONTIGUOUS')
    lib.histogram.argtypes = [buffer(np.uint16), buffer(np.uint16), buffer(np.uint8), ctypes.c_int,
                              ctypes.c_int, ctypes.c_int, buffer(np.uint32)]
    lib.raster.argtypes = [buffer(np.uint32), buffer(np.uint8), ctypes.c_int, buffer(np.uint8)]
    return lib

def histogram(events, source):
    t = events['t'].astype(np.int64)
    assert len(t) and np.all(t[1:] >= t[:-1])
    idx = channel_indices(events, source)
    return np.bincount(idx, minlength=2*224**2).astype(np.float32).reshape(2,224,224)

@lru_cache(maxsize=128)
def lookup(mx):
    i = np.arange(mx+1, dtype=np.float32)
    pos, neg = np.meshgrid(i, i, indexing='ij')
    h = np.stack([pos, neg], axis=-1) / mx
    img = h @ np.full((2,3),127,np.float32)
    weights = h.sum(-1,keepdims=True).clip(0,1)
    return np.ascontiguousarray(np.round(img*weights+255.*(1.-weights)).astype(np.uint8)[:,:,0])

def resized(ev, dx, dy):
    lib = raster_library()
    h = np.empty((480,640,2),np.uint32)
    out = np.empty((480,640),np.uint8)
    mx = lib.histogram(np.ascontiguousarray(ev['x'],dtype=np.uint16),
                       np.ascontiguousarray(ev['y'],dtype=np.uint16),
                       np.ascontiguousarray(ev['p'],dtype=np.uint8), len(ev), dx, dy, h)
    assert mx > 0, mx
    lib.raster(h, lookup(mx), mx, out)
    return np.asarray(Image.fromarray(out).resize((298,224),Image.Resampling.BICUBIC).crop((37,0,261,224)))

def normalize(images, device='cuda'):
    x = torch.from_numpy(np.array(images,copy=True)).to(device=device,dtype=torch.float32).div_(255.)
    x = x.unsqueeze(-3).expand(*x.shape[:-2],3,*x.shape[-2:])
    mean = x.new_tensor([.48145466,.4578275,.40821073]).view(3,1,1)
    sd = x.new_tensor([.26862954,.26130258,.27577711]).view(3,1,1)
    return (x-mean)/sd

@lru_cache(maxsize=1)
def eventclip():
    args = SimpleNamespace(openai_clip=local_path('OPENAI_CLIP_SRC','inputs/CLIP'),
                           eventclip=local_path('EVENTCLIP_SRC','inputs/EventCLIP'),
                           nerv=local_path('NERV_SRC','inputs/nerv'),
                           weights=checkpoint('eventclip'),clip_weights=checkpoint('clip'))
    return clip_replay.load_model(args,clip_replay.read_labels(ROOT/'data/class_map.csv'))

def models():
    row = next(r for r in csvrows(ROOT/'data/input_releases.csv')
               if (r['model_set'],r['kind'],r['condition_or_model'])==('full','checkpoint','histogram'))
    model = classifier(checkpoint('histogram'),'histogram',row,1000,'cuda')
    pins = json.loads((ROOT/'extensions/convnext/provenance.json').read_text())
    conv = convnext_model(checkpoint('convnext'),pins['checkpoint']).to(
        device='cuda',memory_format=torch.channels_last)
    # Compile CPU encoders before starting the worker threads.
    dist_library()
    raster_library()
    teacher_encoder()
    return model, conv, eventclip()[0]
