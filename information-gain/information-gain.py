import numpy as np
from collections import Counter

def information_gain(y: list, split_mask: list) -> float:
    def entropy(labels):
        n = len(labels)
        if n == 0:
            return 0.0
        counts = Counter(labels)
        return -sum((c/n) * np.log2(c/n) for c in counts.values())
    
    y = list(y)
    mask = list(split_mask)
    left = [y[i] for i in range(len(y)) if mask[i]]
    right = [y[i] for i in range(len(y)) if not mask[i]]
    n = len(y)
    h_parent = entropy(y)
    h_children = len(left)/n * entropy(left) + len(right)/n * entropy(right)
    return float(h_parent - h_children)