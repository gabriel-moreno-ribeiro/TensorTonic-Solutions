import math
import numpy as np

def xavier_initialization(W: list, fan_in: int, fan_out: int) -> list:
    W = np.array(W, dtype=float)
    L = math.sqrt(6 / (fan_in + fan_out))
    result = W * 2 * L - L
    return np.round(result, 4).tolist()