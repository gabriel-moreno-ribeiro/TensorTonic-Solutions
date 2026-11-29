import numpy as np

def softmax(x: list) -> np.ndarray:
    x = np.array(x, dtype=float)
    if x.ndim == 1:
        x_max = np.max(x)
        exp_x = np.exp(x - x_max)
        return exp_x / np.sum(exp_x)
    else:
        x_max = np.max(x, axis=-1).reshape(-1, 1)
        exp_x = np.exp(x - x_max)
        s = np.sum(exp_x, axis=-1).reshape(-1, 1)
        return exp_x / s