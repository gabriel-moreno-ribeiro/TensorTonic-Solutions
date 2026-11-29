import numpy as np
from collections import Counter

def entropy_node(y: list[int]) -> float:
    n = len(y)
    if n == 0:
        return 0.0
    counts = Counter(y)
    entropy = 0.0
    for c in counts.values():
        p = c / n
        entropy -= p * np.log2(p)
    return float(entropy)