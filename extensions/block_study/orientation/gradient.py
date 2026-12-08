"""Native-resolution unsigned spatial gradient energy in one chronological block."""
from pathlib import Path
import ctypes as ct
import numpy as np

_KERNEL = ct.CDLL(str(Path(__file__).resolve().with_name("gradient.so"))).gradient
_KERNEL.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                    np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")]
_KERNEL.restype = ct.c_int
FIELDS = ("n","span_us","active_pixels","ex","ey","oi")

def measure(events):
    """Return n, span_us, active_pixels, Ex, Ey, OI. Missing OI is np.nan."""
    events = events.reshape(-1)
    if not len(events): return (0, 0, 0, 0, 0, np.nan)
    fields = events.dtype.fields
    assert fields['x'][0] == np.uint16 and fields['y'][0] == np.uint16
    out = np.empty(3,dtype=np.int64)
    if _KERNEL(events.ctypes.data, events.strides[0], fields['x'][1], fields['y'][1], len(events), out):
        raise ValueError('Out-of-bounds event coordinate')
    active, ex, ey = map(int,out)
    span = int(events['t'][-1])-int(events['t'][0])
    return len(events), span, active, ex, ey, (ey-ex)/(ey+ex) if ex+ey else np.nan

if __name__ == "__main__":
    # Independent check of both derivative signs and the boundary treatment.
    from scipy.ndimage import sobel
    rng = np.random.default_rng(5)
    e=np.zeros(15000,dtype=[('x','<u2'),('y','<u2'),('p','?'),('t','<u4')])
    e['x']=rng.integers(0,640,len(e)); e['y']=rng.integers(0,480,len(e));e['t']=np.arange(len(e))
    for ev in [e, e[::2], e[:1], e[:0]]:
        im=np.bincount(ev['x'].astype(int)+640*ev['y'].astype(int),minlength=640*480).reshape(480,640)
        got=measure(ev)
        assert tuple(got[2:5])==(np.count_nonzero(im),*((sobel(im,axis=j)[1:-1,1:-1]**2).sum() for j in [1,0]))
    print("Signed-index and integer Sobel energy reference checks passed.")