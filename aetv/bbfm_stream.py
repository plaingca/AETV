"""PCM block assembly shared by BBFM inference backends."""

import numpy as np

from .bbfm import LATENT_FRAMES

GROUP = LATENT_FRAMES * 960

def pcm_blocks(chunks):
    pending = np.empty(0, np.float32)
    for chunk in chunks:
        pending = np.r_[pending, np.asarray(chunk, dtype=np.float32)]
        stop = len(pending) // GROUP * GROUP
        for start in range(0, stop, GROUP):
            yield pending[start:start + GROUP]
        pending = pending[stop:]
    if pending.size:
        yield np.pad(pending, (0, GROUP - len(pending)))
