import numpy as np

def batch_norm_forward(x: list, gamma: list, beta: list, eps: float = 1e-5) -> np.ndarray:
    x = np.array(x, dtype=float)
    gamma = np.array(gamma, dtype=float)
    beta = np.array(beta, dtype=float)
    if x.ndim == 2:
        mean = np.mean(x, axis=0)
        var = np.var(x, axis=0)
        x_norm = (x - mean) / np.sqrt(var + eps)
        return gamma * x_norm + beta
    elif x.ndim == 4:
        axes = (0, 2, 3)
        mean = np.mean(x, axis=axes, keepdims=True)
        var = np.var(x, axis=axes, keepdims=True)
        x_norm = (x - mean) / np.sqrt(var + eps)
        g = gamma.reshape(1, -1, 1, 1)
        b = beta.reshape(1, -1, 1, 1)
        return g * x_norm + b
    else:
        return x