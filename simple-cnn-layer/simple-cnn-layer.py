import numpy as np

def conv2d(x: list, W: list, b: list) -> np.ndarray:
    x = np.array(x, dtype=float)
    W = np.array(W, dtype=float)
    b = np.array(b, dtype=float)
    N, C, H, Wid = x.shape
    F, C2, HH, WW = W.shape
    H_out = H - HH + 1
    W_out = Wid - WW + 1
    out = np.zeros((N, F, H_out, W_out))
    for n in range(N):
        for f in range(F):
            for i in range(H_out):
                for j in range(W_out):
                    patch = x[n, :, i:i+HH, j:j+WW]
                    out[n, f, i, j] = np.sum(patch * W[f]) + b[f]
    return out