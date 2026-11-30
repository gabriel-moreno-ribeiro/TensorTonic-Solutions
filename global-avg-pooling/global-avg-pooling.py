import numpy as np

def global_avg_pool(x: list) -> list:
    x = np.array(x, dtype=float)
    if x.ndim == 4:
        return np.mean(x, axis=(2, 3))
    elif x.ndim == 3:
        return np.mean(x, axis=(1, 2))
    return np.mean(x)