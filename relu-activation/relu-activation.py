import numpy as np

def relu(x) -> np.ndarray:
    x = np.array(x, dtype=float)
    return np.where(x >= 0, x, 0.0)