import numpy as np

def linear_regression_closed_form(X: list, y: list) -> list:
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)
    w, _, _, _ = np.linalg.lstsq(X, y)
    return w.tolist()