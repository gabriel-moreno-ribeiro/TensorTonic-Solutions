import math
import numpy as np

def he_initialization(W: list, fan_in: int) -> list:
    W = np.array(W, dtype=float)
    L = math.sqrt(6 / fan_in)
    result = W * 2 * L - L
    return np.round(result, 4).tolist()