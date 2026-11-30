import numpy as np

def silhouette_score(X: list, labels: list[int]) -> float:
    X = np.array(X, dtype=float)
    labels = np.array(labels)
    n = len(X)
    classes = np.unique(labels)
    total = 0
    for i in range(n):
        same_mask = (labels == labels[i])
        same_mask[i] = False
        same = X[same_mask]
        a = np.mean(np.linalg.norm(same - X[i], axis=1)) if len(same) > 0 else 0
        b = float('inf')
        for c in classes:
            if c != labels[i]:
                others = X[labels == c]
                d = np.mean(np.linalg.norm(others - X[i], axis=1))
                b = min(b, d)
        s = (b - a) / max(a, b) if max(a, b) > 0 else 0
        total += s
    return float(total / n)