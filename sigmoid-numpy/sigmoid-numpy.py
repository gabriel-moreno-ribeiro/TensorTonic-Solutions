import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    x = np.array(x)
    result = 1 / (1 + np.exp(-x))
    return result.tolist()