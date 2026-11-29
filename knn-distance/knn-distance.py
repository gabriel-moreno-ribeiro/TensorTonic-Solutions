import numpy as np

def knn_distance(X_train: list, X_test: list, k: int) -> np.ndarray:
    train = np.array(X_train, dtype=float)
    test = np.array(X_test, dtype=float)
    if train.ndim == 1:
        train = train[:, None]
        test = test[:, None]
    n_train = train.shape[0]
    n_test = test.shape[0]
    result = np.full((n_test, k), -1, dtype=int)
    for i in range(n_test):
        d = np.sqrt(np.sum((train - test[i]) ** 2, axis=1))
        idx = np.argsort(d)
        actual_k = min(k, n_train)
        result[i, :actual_k] = idx[:actual_k]
    return result