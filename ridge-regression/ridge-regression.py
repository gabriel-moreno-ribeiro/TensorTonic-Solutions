import numpy as np

def ridge_regression(X: list, y: list, lam: float) -> list:
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)
    d = X.shape[1]
    XtX = X.T @ X
    I = np.eye(d)
    w = np.linalg.inv(XtX + lam * I) @ (X.T @ y)
    return w.tolist()