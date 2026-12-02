"""Regenerate all chronological windows, or the source-hashed windows with --hash."""
from block_inference import SCRATCH, main
import sys

if __name__=='__main__':
    if '--hash' in sys.argv:
        from fcntl import flock,LOCK_EX
        SCRATCH.mkdir(parents=True,exist_ok=True)
        with (SCRATCH/'hash.lock').open('a') as lock:
            flock(lock,LOCK_EX)
            main()
    else: main()
