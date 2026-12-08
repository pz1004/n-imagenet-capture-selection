"""Compare all directed and uniform anchor bootstrap values with released arrays."""
from config import *
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--reference-draws',type=Path,default=ROOT/'extensions/budget_starts/results')
reference=parser.parse_args().reference_draws
checks={}
for m in MODELS:
    ours=np.load(RESULT/f'draws_events30000_{m}.npy')
    release=np.load(reference/f'whole_class_{m}.npy',mmap_mode='r')
    old=np.column_stack([release[:,0,0,r,2,k] for k in [1,4] for r in [0,1]])
    delta=np.abs(old-ours)
    checks[m]=dict(shape=list(old.shape),float_noise_max=float(delta.max()),different_above_numerical=int((delta>1e-11).sum()))
    assert np.allclose(ours,old,rtol=0,atol=1e-11),checks[m]
dump(RESULT/'anchor_draws.json',checks)
