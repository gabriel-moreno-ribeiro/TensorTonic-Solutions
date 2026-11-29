import numpy as np

def kl_divergence(p: list, q: list, eps: float = 1e-12) -> float:
    p = np.array(p, dtype=float)
    q = np.array(q, dtype=float)
    q = np.maximum(q, eps)
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])) + np.sum(p[~mask]))