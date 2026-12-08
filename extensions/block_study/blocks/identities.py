"""Check the split, label map, event archives and original model files before regeneration."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
from config import CHECK, INPUTS, RESULT, ROOT, SPLIT, dump, rawfile, sha
from gpu_inputs import checkpoint

def verify(output):
    expected = {
        SPLIT: '97543b377f4e606bd7984767e6e5436fe509a8585f5f556f68e7a481f965bb01',
        CHECK/'class_map.csv': '8e51451f7d596d33b4a6d06de7c91a2493efff1b6feb75d4f745a0c7499dd346',
        checkpoint('histogram'): 'be0191be61aa77b0ecee98147a0a8212279d9a259f5c0e5b4926a9a573d520c6',
        checkpoint('convnext'): '675d87cb751fb5ee00b7f5f5a1653ead89d99bd2df5cf08eb1070ae74bbe3102',
        checkpoint('eventclip'): 'e6cf3567c299703cf59cea39163b0ef9d1018300eec718cd92d57fc1aa393ebb',
        checkpoint('clip'): '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f',
    }
    for name in ('vertical','horizontal','square'):
        expected[rawfile(name)] = INPUTS[name]['sha256']
    matched = {}
    for path, digest in expected.items():
        actual = sha(path)
        if actual != digest:
            raise ValueError(f'Unexpected SHA-256 for {path}')
        matched[path.name] = actual
    dump(output, dict(checked_utc=datetime.now(timezone.utc).isoformat(),sha256=matched))

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=RESULT/'input_identity.json')
    verify(parser.parse_args().output)
