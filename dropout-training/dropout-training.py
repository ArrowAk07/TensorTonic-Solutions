import numpy as np

def dropout(x, p=0.5, rng=None):
    x = np.asarray(x, dtype=float)

    mask = rng.random(x.shape) #np.random.random(x.shape) 
    keep = 1 - p
    mask = mask > p
    mask = mask / keep
    x = x * mask

    return x, mask