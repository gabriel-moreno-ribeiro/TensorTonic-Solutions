import numpy as np

def maxpool_forward(X: list, pool_size: int, stride: int) -> list:
    X = np.array(X, dtype=float)
    if X.ndim == 2:
        H, W = X.shape
        H_out = (H - pool_size) // stride + 1
        W_out = (W - pool_size) // stride + 1
        out = np.zeros((H_out, W_out))
        for i in range(H_out):
            for j in range(W_out):
                out[i, j] = np.max(X[i*stride:i*stride+pool_size, j*stride:j*stride+pool_size])
        return out.tolist()
    elif X.ndim == 4:
        N, C, H, W = X.shape
        H_out = (H - pool_size) // stride + 1
        W_out = (W - pool_size) // stride + 1
        out = np.zeros((N, C, H_out, W_out))
        for i in range(H_out):
            for j in range(W_out):
                out[:, :, i, j] = np.max(X[:, :, i*stride:i*stride+pool_size, j*stride:j*stride+pool_size], axis=(2, 3))
        return out.tolist()
    return X.tolist()