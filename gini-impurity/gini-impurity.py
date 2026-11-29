import numpy as np
from collections import Counter

def gini_impurity(y_left: list, y_right: list) -> float:
    def gini(y):
        if len(y) == 0:
            return 0.0
        counts = Counter(y)
        n = len(y)
        return sum(c / n * (1 - c / n) for c in counts.values())
    n_left = len(y_left)
    n_right = len(y_right)
    total = n_left + n_right
    if total == 0:
        return 0.0
    return float((n_left * gini(y_left) + n_right * gini(y_right)) / total)