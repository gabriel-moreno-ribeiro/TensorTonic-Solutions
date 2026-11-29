import numpy as np
from collections import Counter

def decision_tree_split(X: list, y: list) -> list:
    X = np.array(X, dtype=float)
    y = np.array(y)
    
    def entropy(labels):
        n = len(labels)
        if n == 0:
            return 0
        counts = Counter(labels.tolist())
        return -sum((c/n) * np.log2(c/n) for c in counts.values())
    
    best_feat = 0
    best_thresh = 0
    best_gain = -1
    parent_e = entropy(y)
    
    for feat in range(X.shape[1]):
        vals = np.unique(X[:, feat])
        for i in range(len(vals) - 1):
            thresh = (vals[i] + vals[i+1]) / 2
            left = y[X[:, feat] <= thresh]
            right = y[X[:, feat] > thresh]
            n = len(y)
            gain = parent_e - (len(left)/n * entropy(left) + len(right)/n * entropy(right))
            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thresh = thresh
    
    return [best_feat, float(best_thresh)]